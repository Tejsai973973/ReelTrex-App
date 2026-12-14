from argparse import ArgumentParser
from bisect import bisect_left,bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass,field
from fractions import Fraction
from html import unescape
from itertools import count
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import csv
import json
import math
import re
import sys

import av
import numpy as np


# here we read and write the video with PyAV
SAMPLE_FPS=4
WIDTH,HEIGHT=160,90
OUTPUT_FPS=30
AUDIO_RATE=48000
TEXT_CODECS={"subrip","ass","ssa","webvtt","mov_text","text","eia_608"}


def video_info(path):
    # here we get the video duration and find the audio and subtitle streams
    with av.open(str(path)) as video:
        stream=next((s for s in video.streams.video
                     if not s.disposition & av.stream.Disposition.attached_pic),None)
        if stream is None:
            raise ValueError("The input has no video stream.")
        duration=float(stream.duration*stream.time_base) if stream.duration else (video.duration or 0)/av.time_base
        if not math.isfinite(duration) or duration<=0:
            raise ValueError("Could not determine the video's duration.")
        audio=video.streams.audio[0].index if video.streams.audio else None
        captions=[s.index for s in video.streams.subtitles if s.codec_context.name in TEXT_CODECS]
        return duration,stream.index,audio,captions


def embedded_captions(path,index):
    # here we turn the built-in subtitles into text with timestamps
    rows=[]
    with av.open(str(path)) as video:
        origin=(video.start_time or 0)/av.time_base
        for packet in video.demux(video.streams[index]):
            if packet.pts is None or not packet.duration:
                continue
            texts=[]
            for subtitle in packet.decode():
                for item in getattr(subtitle,"rects",(subtitle,)):
                    text=getattr(item,"dialogue",None) or getattr(item,"text",b"")
                    if isinstance(text,bytes):
                        text=text.decode("utf-8",errors="replace")
                    if text:
                        texts.append(re.sub(r"\{[^}]*\}","",text).replace(r"\N"," "))
            if texts:
                start=float(packet.pts*packet.time_base)-origin
                end=start+float(packet.duration*packet.time_base)
                rows.append(f"{len(rows)+1}\n{srt_clock(start)} --> {srt_clock(end)}\n{' '.join(texts)}\n")
    return "\n".join(rows)


def read_audio(path,index,start,length,rate,layout):
    # here we line up the audio samples with the video timestamps
    channels=1 if layout=="mono" else 2
    samples=np.zeros((channels,round(length*rate)),dtype=np.float32)
    with av.open(str(path)) as video:
        stream=video.streams[index]
        origin=(video.start_time or 0)/av.time_base
        if start>0:
            video.seek(int((origin+start)/stream.time_base),stream=stream,backward=True)
        resampler=av.AudioResampler(format="fltp",layout=layout,rate=rate)
        position=0

        def copy(frame):
            nonlocal position
            if frame.time is not None:
                position=round((frame.time-origin-start)*rate)
            left=max(0,position)
            right=min(samples.shape[1],position+frame.samples)
            if right>left:
                samples[:,left:right]=frame.to_ndarray()[:,left-position:right-position]
            position+=frame.samples

        for frame in video.decode(stream):
            if frame.time is not None and frame.time-origin>=start+length:
                break
            for out in resampler.resample(frame):
                copy(out)
        for out in resampler.resample(None):
            copy(out)
    return samples


def transcription_audio(path):
    # here we prepare mono audio at 16 kHz for Whisper
    duration,_,audio,_=video_info(path)
    if audio is None:
        raise ValueError("The input has no audio. Supply an SRT or VTT file.")
    return read_audio(path,audio,0,duration,16000,"mono")[0]


def sample_frames(path,index,start,count,fps):
    # here we read frames at evenly spaced times
    with av.open(str(path)) as video:
        stream=video.streams[index]
        origin=(video.start_time or 0)/av.time_base
        if start>0:
            video.seek(int((origin+start)/stream.time_base),stream=stream,backward=True)
        previous=None
        number=0
        time=start-1/fps
        step=1/float(stream.average_rate or fps)
        for frame in video.decode(stream):
            time=frame.time-origin if frame.time is not None else time+step
            while number<count and start+number/fps<time-1e-7:
                yield previous if previous is not None else frame
                number+=1
            if number==count:
                return
            previous=frame
        if previous is None:
            raise ValueError("Could not decode frames for a selected clip.")
        for _ in range(number,count):
            yield previous


def histograms(frame):
    # here we split the frame into four parts and make one histogram for each
    blocks=frame.reshape(2,HEIGHT//2,2,WIDTH//2).transpose(0,2,1,3).reshape(4,-1)
    counts=np.bincount((blocks//16+16*np.arange(4)[:,None]).ravel(),minlength=64)
    return counts.reshape(4,16)/blocks.shape[1]


def analyze_visuals(path,video_index,duration):
    # so here we compare consecutive sampled frames using pixel differences and histograms
    cuts=[]
    motion=[0.0]
    previous=None
    total=math.ceil(duration*SAMPLE_FPS)
    for i,frame in enumerate(sample_frames(path,video_index,0,total,SAMPLE_FPS)):
        gray=frame.reformat(width=WIDTH,height=HEIGHT,format="gray").to_ndarray().astype(np.int16)
        hist=histograms(gray)
        if previous is not None:
            difference=float(np.mean(np.abs(gray-previous)>18))
            distance=float(np.abs(hist-previous_hist).sum()/8)
            if distance>=0.42 and difference>=0.50:
                # here we count a likely shot cut separately from normal movement
                if not cuts or i/SAMPLE_FPS-cuts[-1]>=0.75:
                    cuts.append(i/SAMPLE_FPS)
                difference=0.0
            motion.append(difference)
        previous,previous_hist=gray,hist
    return np.r_[0,np.cumsum(motion)],cuts


def visual_scores(motion,cuts,start,end):
    left=min(len(motion)-1,math.ceil(start*SAMPLE_FPS))
    right=min(len(motion)-1,math.ceil(end*SAMPLE_FPS))
    activity=float((motion[right]-motion[left])/max(1,right-left))
    cut_count=bisect_left(cuts,end)-bisect_left(cuts,start)
    return activity,cut_count*10/(end-start)


def fit_frame(frame,width,height,sar):
    # here we resize each frame and add padding when needed to keep its shape
    aspect=frame.width*sar/frame.height
    w=max(2,round(min(width,height*aspect)/2)*2)
    h=max(2,round(min(height,width/aspect)/2)*2)
    if (w,h)==(width,height):
        return frame.reformat(width=w,height=h,format="yuv420p")
    image=np.zeros((height,width,3),dtype=np.uint8)
    x,y=(width-w)//2,(height-h)//2
    image[y:y+h,x:x+w]=frame.reformat(width=w,height=h,format="rgb24").to_ndarray()
    return av.VideoFrame.from_ndarray(image,format="rgb24").reformat(format="yuv420p")


def write_clips(clips,output,width,height,keep_audio):
    # here we give the frames new timestamps so all the clips play as one reel
    step=AUDIO_RATE//OUTPUT_FPS
    written=0
    with av.open(str(output),"w",options={"movflags":"+faststart"}) as reel:
        try:
            codec=av.Codec("libx264","w").name
        except av.codec.codec.UnknownCodecError:
            codec="mpeg4"
        video=reel.add_stream(codec,rate=OUTPUT_FPS)
        video.width,video.height=width,height
        video.pix_fmt="yuv420p"
        video.codec_context.thread_count=2
        if codec=="libx264":
            video.options={"preset":"veryfast","crf":"20"}
        else:
            video.bit_rate=2_000_000
        audio=reel.add_stream("aac",rate=AUDIO_RATE) if keep_audio else None
        if audio is not None:
            audio.layout="stereo"
            audio.bit_rate=128000
        for path,vi,ai,start,end in clips:
            with av.open(str(path)) as source:
                sar=float(source.streams[vi].sample_aspect_ratio or 1)
            count=frame_count(start,end)
            if audio is not None:
                pcm=read_audio(path,ai,start,count/OUTPUT_FPS,AUDIO_RATE,"stereo")
            for i,frame in enumerate(sample_frames(path,vi,start,count,OUTPUT_FPS)):
                image=fit_frame(frame,width,height,sar)
                image.pts=written
                image.time_base=Fraction(1,OUTPUT_FPS)
                reel.mux(video.encode(image))
                if audio is not None:
                    sound=av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm[:,i*step:(i+1)*step]),
                                                     format="fltp",layout="stereo")
                    sound.sample_rate=AUDIO_RATE
                    sound.time_base=Fraction(1,AUDIO_RATE)
                    sound.pts=written*step
                    reel.mux(audio.encode(sound))
                written+=1
        reel.mux(video.encode())
        if audio is not None:
            reel.mux(audio.encode())


def render(path,video_idx,audio_idx,segments,output):
    with av.open(str(path)) as source:
        stream=source.streams[video_idx]
        width=max(2,round(stream.width*float(stream.sample_aspect_ratio or 1)/2)*2)
        height=max(2,stream.height//2*2)
    clips=[(path,video_idx,audio_idx,s.start,s.end) for s in segments]
    write_clips(clips,output,width,height,audio_idx is not None)


def frame_count(start,end):
    return max(1,int((end-start)*OUTPUT_FPS+1e-6))


def reel_length(start,end):
    return frame_count(start,end)/OUTPUT_FPS


# here we read captions or transcribe the audio and find speech boundaries
TIMESTAMP=r"(?:\d{1,}:)?\d{2}:\d{2}[,.]\d{3}"
TIMING=re.compile(rf"^\s*({TIMESTAMP})\s*-->\s*({TIMESTAMP})(?:\s.*)?$")
SPEAKER=re.compile(r"^(?:>+\s*)?(?:[A-Z][A-Z .'-]{1,28}:\s+|>+\s*)")
SOUND=re.compile(r"\[(?:[^\]]+)\]|\((?i:music|applause|laughter|crosstalk|inaudible)\)")
END_SENTENCE=re.compile(r"""[.!?]["'”’)]*$""")
ABBREVIATION=re.compile(r"(?:\b(?:mr|mrs|ms|dr|st|sen|rep|vs|u\.s|u\.k)|\b[A-Za-z])\.$",re.I)
PROMO=re.compile(r"\b(?:we(?:'ll| will) be right back|after (?:this|the) (?:short )?break|"
                 r"stay with us|brought to you by|call now to order|paid (?:advertisement|programming))\b",re.I)
DEPENDENT=re.compile(r"^(?:he|she|they|it|that|this|these|those|therefore|however|"
                     r"but|and|so|because|then|there|also)\b",re.I)


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    speaker: bool=False


@dataclass(frozen=True)
class Unit:
    start: float
    end: float
    text: str
    complete: bool
    block: int
    needs_context: bool=False


def clock(value):
    if ":" not in value:
        return float(value)
    result=0.0
    for part in value.replace(",",".").split(":"):
        result=result*60+float(part)
    return result


def read_cues(text,duration,offset=0):
    # here we get the start time, end time and clean text from each subtitle
    lines=text.replace("\ufeff","").splitlines()
    cues=[]
    index=0
    while index<len(lines):
        match=TIMING.match(lines[index])
        index+=1
        if not match:
            continue
        start,end=(clock(value)+offset for value in match.groups())
        payload=[]
        while index<len(lines) and lines[index].strip() and not TIMING.match(lines[index]):
            payload.append(lines[index])
            index+=1
        clean=" ".join(unescape(re.sub(r"<[^>]+>","",line)).strip() for line in payload)
        clean=" ".join(SOUND.sub(" ",clean).replace("♪"," ").split())
        speaker=bool(SPEAKER.match(clean))
        clean=SPEAKER.sub("",clean).strip()
        if clean and end>0 and start<duration and end>start:
            cues.append(Cue(max(0,start),min(duration,end),clean,speaker))
    return sorted(cues,key=lambda cue:(cue.start,cue.end))


def load_cues(video,subtitle,streams,duration,offset,transcribe):
    # here we check for a supplied file, a matching subtitle file or a built-in track
    if subtitle:
        return read_cues(subtitle.read_text(encoding="utf-8-sig"),duration,offset),subtitle.name
    if not transcribe:
        for extension in (".srt",".vtt",".cc5.srt",".cc1.srt"):
            path=video.with_suffix(extension)
            if path.is_file():
                cues=read_cues(path.read_text(encoding="utf-8-sig"),duration,offset)
                if cues:
                    return cues,path.name
        for index in streams:
            try:
                text=embedded_captions(video,index)
            except (ValueError,av.FFmpegError):
                continue
            cues=read_cues(text,duration,offset)
            if cues:
                return cues,f"embedded subtitle stream {index}"
        # if we have no captions, we use Whisper to get them from the audio
        transcribe="tiny.en"
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise ValueError("Install faster-whisper to use --transcribe.") from error
    audio=transcription_audio(video)
    model=WhisperModel(transcribe,device="cpu",compute_type="int8")
    segments,_=model.transcribe(audio,language="en",vad_filter=True)
    cues=[Cue(max(0,s.start+offset),min(duration,s.end+offset),s.text.strip())
          for s in segments if s.text.strip() and s.start+offset<duration
          and s.end+offset>0 and s.end>s.start]
    return cues,f"faster-whisper ({transcribe})"


def read_intervals(path):
    if path is None:
        return []
    intervals=[]
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        if not {"start","end"}.issubset(reader.fieldnames or []):
            raise ValueError("Interval CSV needs start,end columns.")
        for line,row in enumerate(reader,2):
            try:
                start,end=clock(row["start"].strip()),clock(row["end"].strip())
            except (ValueError,AttributeError) as error:
                raise ValueError(f"Invalid time in {path}, line {line}.") from error
            if not (math.isfinite(start) and math.isfinite(end) and 0<=start<end):
                raise ValueError(f"Invalid interval in {path}, line {line}.")
            intervals.append((start,end))
    return sorted(intervals)


def overlaps(start,end,intervals):
    return any(start<b and end>a for a,b in intervals)


def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?",text.lower().replace("’","'"))


def is_complete(text):
    return bool(END_SENTENCE.search(text) and not ABBREVIATION.search(text))


def speech_units(cues,excluded,max_clip,gap):
    # so here we group subtitle lines into units of speech
    units=[]
    current=[]
    block=0
    previous=None
    needs_context=False

    def flush():
        if current:
            text=" ".join(cue.text for cue in current)
            units.append(Unit(current[0].start,max(c.end for c in current),text,
                              is_complete(text),block,needs_context))
            current.clear()

    for cue in cues:
        if overlaps(cue.start,cue.end,excluded):
            flush()
            block+=1
            previous=None
            needs_context=False
            continue
        separated=previous is not None and (
            cue.start-previous.end>=gap or overlaps(previous.end,cue.start,excluded)
        )
        # here we remove repeated words from overlapping captions
        if previous and not separated and cue.start<previous.end and not cue.speaker:
            old,new=previous.text.split(),cue.text.split()
            if previous.text.casefold()==cue.text.casefold():
                continue
            if len(old)>=3 and [w.casefold() for w in new[:len(old)]]==[w.casefold() for w in old]:
                cue=Cue(max(cue.start,min(previous.end,cue.end-0.01)),cue.end,
                        " ".join(new[len(old):]))
        if separated:
            flush()
            block+=1
            needs_context=False
        if current and (cue.speaker or cue.end-current[0].start>max_clip):
            needs_for_next=not is_complete(current[-1].text)
            flush()
            needs_context=needs_for_next and not cue.speaker
        current.append(cue)
        if is_complete(cue.text):
            flush()
            needs_context=False
        previous=cue
    flush()
    return units


def srt_clock(seconds):
    milliseconds=max(0,round(seconds*1000))
    h,rest=divmod(milliseconds,3600000)
    m,rest=divmod(rest,60000)
    s,ms=divmod(rest,1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def retime(cues,segments):
    # here we shift the captions to match the selected clips in the output reel
    events=[]
    index=0
    for segment,output_start,length in segments:
        while index<len(cues) and cues[index].end<=segment.start:
            index+=1
        group=None
        for cue in cues[index:]:
            if cue.start>=segment.end:
                break
            start=max(cue.start,segment.start)
            end=min(cue.end,segment.start+length)
            if end-start<0.025:
                continue
            start,end=output_start+start-segment.start,output_start+end-segment.start
            if group and start-group[1]<=0.45 and end-group[0]<=3.5 and not cue.speaker and (
                len(group[2])+len(cue.text)<82 and (group[1]-group[0]<1 or cue.end-cue.start<0.85)
            ):
                group=(group[0],max(group[1],end),f"{group[2]} {cue.text}")
            else:
                if group:
                    events.append(group)
                group=(start,end,cue.text)
        if group:
            events.append(group)
    return "\n".join(f"{i}\n{srt_clock(start)} --> {srt_clock(end)}\n{text}\n"
                     for i,(start,end,text) in enumerate(events,1))


# here we score the candidate clips and restore the chosen clips to source order
STOP=set("""a about all also am an and any are as at be because been being but by can could
did do does down for from get go going got had has have he her here him his how i if in
into is it its just like may me might more most much my no now of on one only or other
our out over really said say says see she so some than that the their them then there
these they this those through to too up us very was we well were what when where which
while who why will with would you your i'm it's we're they're that's isn't don't""".split())
FACT=re.compile(r"\b(?:announced|approved|confirmed|reported|estimated|found|signed|"
                r"released|launched|voted|ordered|began|ended|increased|decreased|"
                r"reopened|closed|reached|millions?|billions?|percent)\b",re.I)


@dataclass
class Candidate:
    start: float
    end: float
    text: str
    complete: bool
    context: bool
    motion: float
    cuts: float
    vector: dict=field(default_factory=dict)
    text_score: float=0.0
    visual_score: float=0.0
    score: float=0.0

    @property
    def duration(self):
        return self.end-self.start


def propose(units,duration,excluded,minimum,maximum,motion,cuts):
    # here we test groups of nearby sentences as possible clips
    candidates=[]
    for i,first in enumerate(units):
        left=units[i-1].end if i else 0.0
        start=first.start-min(0.18,max(0,first.start-left)/2)
        if overlaps(start,first.start,excluded):
            start=first.start
        texts=[]
        end=first.end
        for j in range(i,len(units)):
            last=units[j]
            end=max(end,last.end)
            if last.block!=first.block or end-start>maximum or PROMO.search(last.text):
                break
            texts.append(last.text)
            if end-start<minimum or overlaps(start,end,excluded):
                continue
            right=units[j+1].start if j+1<len(units) else duration
            finish=end+min(0.18,maximum-(end-start),max(0,right-end)/2)
            if overlaps(end,finish,excluded):
                finish=end
            text=" ".join(texts)
            if len(words(text))<5:
                continue
            explained=not first.needs_context and not DEPENDENT.match(first.text)
            activity,rate=visual_scores(motion,cuts,start,finish)
            candidates.append(Candidate(start,finish,text,last.complete,explained,activity,rate))
    return candidates


def terms(text):
    return [term for term in words(text) if len(term)>2 and term not in STOP]


def normalize(vector):
    norm=math.sqrt(sum(value*value for value in vector.values()))
    return {key:value/norm for key,value in vector.items()} if norm else {}


def dot(a,b):
    if len(a)>len(b):
        a,b=b,a
    return sum(value*b.get(key,0) for key,value in a.items())


def rank(candidates,units,visual_weight):
    # here we use TF-IDF to find clips that discuss the main topic of the input
    docs=[Counter(terms(unit.text)) for unit in units if not PROMO.search(unit.text)]
    frequency=Counter(term for doc in docs for term in doc)
    idf={term:1+math.log((1+len(docs))/(1+count)) for term,count in frequency.items()}

    def vector(counts):
        return normalize({term:(1+math.log(count))*idf.get(term,1)
                          for term,count in counts.items()})

    # here we get one TF-IDF vector that represents the input transcript
    centroid=Counter()
    for doc in docs:
        centroid.update(vector(doc))
    centroid=normalize(centroid)
    centralities=[]
    information=[]
    for candidate in candidates:
        vocabulary=Counter(terms(candidate.text))
        candidate.vector=vector(vocabulary)
        centralities.append(dot(candidate.vector,centroid))
        information.append(sum(idf.get(term,1) for term in vocabulary)/candidate.duration)

    centrality_scale=max(0.01,float(np.percentile(centralities,90)))
    information_scale=max(0.01,float(np.percentile(information,90)))
    motion_scale=max(0.04,float(np.percentile([c.motion for c in candidates],90)))
    for candidate,centrality,density in zip(candidates,centralities,information):
        factual=min(1,(len(FACT.findall(candidate.text))+bool(re.search(r"\d",candidate.text)))/2)
        candidate.text_score=(0.32*min(1,centrality/centrality_scale)+
                              0.28*min(1,density/information_scale)+0.15*factual+
                              0.15*candidate.complete+0.10*candidate.context)
        # here we limit the contribution from rapid cuts so speech still has a strong effect
        candidate.visual_score=0.75*min(1,candidate.motion/motion_scale)+0.25*min(1,candidate.cuts/2)
        candidate.score=(1-visual_weight)*candidate.text_score+visual_weight*candidate.visual_score


def select(candidates,budget,visual_weight):
    # so here we choose clips that fit the time limit and skip repeated content
    selected=[]
    remaining=budget
    while True:
        best=None
        best_key=None
        for candidate in candidates:
            if candidate.duration>remaining+1e-8 or any(
                candidate.start<other.end and candidate.end>other.start for other in selected
            ):
                continue
            similarity=max((dot(candidate.vector,other.vector) for other in selected),default=0)
            if visual_weight<1 and similarity>=0.82:
                continue
            coverage=min(1,candidate.duration/max(1,min(remaining,22)))
            duplicate_penalty=0.33*(1-visual_weight)*similarity
            key=(candidate.score-duplicate_penalty+0.12*coverage,-candidate.start)
            if best_key is None or key>best_key:
                best,best_key=candidate,key
        if best is None:
            break
        selected.append(best)
        remaining-=best.duration
    return sorted(selected,key=lambda segment:segment.start)


def union(intervals):
    merged=[]
    for start,end in sorted(intervals):
        if merged and start<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:
            merged.append((start,end))
    return merged


def evaluate(predicted,reference):
    # here we measure how many selected seconds match the reference highlights
    chosen=union(predicted)
    gold=union(reference)
    intersection=sum(max(0,min(b,d)-max(a,c)) for a,b in chosen for c,d in gold)
    chosen_seconds=sum(b-a for a,b in chosen)
    gold_seconds=sum(b-a for a,b in gold)
    precision=intersection/chosen_seconds if chosen_seconds else 0
    recall=intersection/gold_seconds if gold_seconds else 0
    iou=intersection/(chosen_seconds+gold_seconds-intersection) if gold_seconds or chosen_seconds else 0
    return {"precision":round(precision,4),"recall":round(recall,4),
            "f1":round(2*precision*recall/(precision+recall),4) if precision+recall else 0,
            "temporal_iou":round(iou,4),"overlap_seconds":round(intersection,3)}


def manifest(args,video,duration,caption_source,segments,actual,cuts,candidate_count,reference,sources):
    # here we collect clip times, scores and durations for the JSON file
    offset=float(args.source_offset)
    starts=[clip.at for clip in sources]
    rows=[]
    windows=[]
    reel_start=0.0
    for segment in segments:
        length=reel_length(segment.start,segment.end)
        windows.append((segment,reel_start,length))
        row={
            "input_start":round(segment.start,3),"input_end":round(segment.end,3),
            "source_start":round(offset+segment.start,3),"source_end":round(offset+segment.end,3),
            "source_timecode":srt_clock(offset+segment.start).replace(",","."),
            "reel_start":round(reel_start,3),"reel_end":round(reel_start+length,3),
            "transcript":segment.text,"score":round(segment.score,4),
            "text_score":round(segment.text_score,4),"visual_score":round(segment.visual_score,4),
            "motion_fraction":round(segment.motion,4),"cuts_per_10s":round(segment.cuts,4),
            "caption_ends_at_sentence":segment.complete,
            "independent_caption_start":segment.context
        }
        # here we look up the actual broadcast time even when some previews were skipped
        if sources:
            clip=sources[bisect_right(starts,segment.start)-1]
            start=clip.start+segment.start-clip.at
            end=clip.start+segment.end-clip.at
            row.update(archive_id=clip.episode,source_start=round(start,3),
                       source_end=round(end,3),source_timecode=srt_clock(start).replace(",","."))
        rows.append(row)
        reel_start+=length
    data={
        "source_file":video.name,"archive_id":args.archive_id,
        "source_url":f"https://archive.org/details/{args.archive_id}" if args.archive_id else None,
        "source_offset_seconds":None if len(sources)>1 else offset,"caption_source":caption_source,
        "input_duration_seconds":round(duration,3),"budget_seconds":args.budget,
        "selected_source_seconds":round(sum(s.duration for s in segments),3),
        "reel_duration_seconds":round(actual,3),"compression_ratio":round(duration/actual,2),
        "visual_weight":args.visual_weight,"detected_shot_changes":len(cuts),
        "candidate_count":candidate_count,"segments":rows
    }
    if sources:
        data["source_ranges"]=[
            {"archive_id":c.episode,"source_start":c.start,"source_end":c.end,
             "input_start":c.at,"input_end":c.at+c.end-c.start}
            for c in sources
        ]
    if reference:
        data["evaluation"]=evaluate([(s.start,s.end) for s in segments],reference)
    return data,windows


# here we get the episode name and timestamps from each Archive link
EPISODE="FOXNEWS_20100417_150000_Forbes_on_FOX"
STARTS=(60,120,180,240)
MINUTE=60
CLIP_LINK=re.compile(
    r"https?://(?:www\.)?archive\.org/details/([A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"/start/(\d+)/end/(\d+)/?(?:[?#].*)?",re.I
)


@dataclass
class ArchiveClip:
    episode: str
    start: int
    end: int
    at: int=0


def read_link(link):
    # here we split the Archive link into the episode ID and preview times
    match=CLIP_LINK.fullmatch(link.strip().strip('"'))
    if not match:
        raise ValueError("Use an Archive clip link ending in /start/0/end/60 or a similar time range.")
    episode,start,end=match.groups()
    start,end=int(start),int(end)
    if not 0<end-start<=MINUTE:
        raise ValueError("Each Archive preview must be between 1 and 60 seconds.")
    return ArchiveClip(episode,start,end)


def order_clips(clips):
    # here we sort clips in broadcast order and keep overlapping footage only once
    episodes={}
    for clip in clips:
        episodes.setdefault(clip.episode,[]).append(clip)
    ordered=[]
    for group in episodes.values():
        last_end=0
        for clip in sorted(group,key=lambda clip:(clip.start,-clip.end)):
            start=max(last_end,clip.start)
            if start<clip.end:
                ordered.append((clip,start))
                last_end=clip.end
    return ordered


def download(clip,path):
    url=(f"https://archive.org/download/{clip.episode}/{clip.episode}.mp4"
         f"?start={clip.start}&end={clip.end}&x=ignore.mp4")
    print(f"Downloading - {clip.episode} - {clip.start}s to {clip.end}s",flush=True)
    try:
        with urlopen(url,timeout=45) as response, path.open("wb") as file:
            copyfileobj(response,file)
    except OSError as error:
        raise ValueError(f"Could not download the public preview at {clip.start}s - {error}") from error
    duration,video,audio,_=video_info(path)
    if abs(duration-(clip.end-clip.start))>0.3 or audio is None:
        raise ValueError(f"Expected a {clip.end-clip.start}-second preview with audio at {clip.start}s.")
    return video,audio


def join_clips(clips,output):
    # here we join the downloaded previews and remember where they came from
    folder=output.parent
    sources=[]
    ranges=[]
    at=0
    for i,(clip,start) in enumerate(clips):
        raw=folder/f"preview_{i}.mp4"
        video,audio=download(clip,raw)
        ranges.append((raw,video,audio,start-clip.start,clip.end-clip.start))
        if sources and sources[-1].episode==clip.episode and sources[-1].end==start:
            sources[-1].end=clip.end
        else:
            sources.append(ArchiveClip(clip.episode,start,clip.end,at))
        at+=clip.end-start
    # make the previews the same size so they can share one video track
    write_clips(ranges,output,640,360,True)
    return sources


def output_name(args):
    # here we use the show name, episode date and selected time range in the file names
    if args.video is not None:
        return re.sub(r"[^A-Za-z0-9_-]+","_",args.video.stem).strip("_")[:80] or "video"
    first,start=args.clips[0]
    match=re.fullmatch(r"[^_]+_(\d{8})_\d{6}_(.+)",first.episode)
    name=f"{match[2]}_{match[1]}" if match else first.episode
    name=re.sub(r"[^A-Za-z0-9_-]+","_",name).strip("_")[:80]
    episodes=len({clip.episode for clip,_ in args.clips})
    if episodes==1:
        return f"{name}_{start}-{args.clips[-1][0].end}s"
    return f"{name}_plus_{episodes-1}"


@contextmanager
def reserve_name(folder,base):
    # use a new number when the same footage has already been processed
    for number in count(1):
        name=f"{base}_{number}" if number>1 else base
        lock=folder/f".{name}.lock"
        try:
            lock.mkdir()
        except FileExistsError:
            continue
        try:
            if (folder/name).exists() or (folder/name).is_symlink():
                continue
            yield name
            return
        finally:
            lock.rmdir()


def parse_args():
    parser=ArgumentParser(description="Build a reel from a local video or public Archive preview links.")
    parser.add_argument("video",nargs="?",help="Local video path or an Archive clip link.")
    parser.add_argument("--captions",type=Path,help="SRT or WebVTT synchronized to the local video.")
    parser.add_argument("--output",type=Path,default=Path("videos"),help="Folder for the generated files.")
    parser.add_argument("--budget",type=float,help="Maximum selected source seconds.")
    parser.add_argument("--min-clip",type=float)
    parser.add_argument("--max-clip",type=float,help="Maximum length of a single clip.")
    parser.add_argument("--caption-gap",type=float,default=4.5,help="Split speech after this gap (seconds).")
    parser.add_argument("--visual-weight",type=float,default=0.20,help="1 for the visual ranking baseline.")
    parser.add_argument("--exclude",type=Path,help="CSV of local commercial/excluded intervals.")
    parser.add_argument("--reference",type=Path,help="CSV of manually annotated local highlights.")
    parser.add_argument("--archive-id",help="Internet Archive identifier for dataset provenance.")
    parser.add_argument("--caption-offset",type=float,default=0,help="Seconds added to caption timestamps.")
    parser.add_argument("--source-offset",type=float,default=0,help="Local video start in the original broadcast.")
    parser.add_argument("--transcribe",nargs="?",const="base.en",metavar="MODEL",
                        help="Use faster-whisper ASR directly with an optional model name or folder.")
    args=parser.parse_args()

    # here we read a local path or Archive links, or use the example if the input is blank
    interactive=args.video is None
    value=input("Enter an Archive clip link or video path (Enter for the example) - ") if interactive else args.video
    value=value.strip().strip('"')
    args.video=None
    args.clips=[]
    if not value:
        args.clips=[ArchiveClip(EPISODE,start,start+MINUTE) for start in STARTS]
    elif value.lower().startswith(("http://","https://")):
        args.clips=[read_link(value)]
        if interactive:
            print("Paste more links, one per line. Press Enter on a blank line to start.",flush=True)
            for line in sys.stdin:
                if not line.strip():
                    break
                args.clips.append(read_link(line))
    else:
        args.video=Path(value)
        if interactive and not args.captions and not args.transcribe:
            caption=input("Enter SRT or VTT path (Enter for automatic) - ").strip().strip('"')
            args.captions=Path(caption) if caption else None

    args.clips=order_clips(args.clips)
    if args.clips:
        episodes={clip.episode for clip,_ in args.clips}
        args.archive_id=args.clips[0][0].episode if len(episodes)==1 else None
        args.source_offset=args.clips[0][1]
    if args.budget is None:
        # here we use 30% up to 60 seconds for previews and 90 seconds for a local file
        total=sum(clip.end-start for clip,start in args.clips)
        args.budget=min(60,max(0.5,0.3*total)) if args.clips else 90
    if args.min_clip is None:
        args.min_clip=min(8,args.budget)
    if args.max_clip is None:
        args.max_clip=24 if args.clips else 26

    values=(args.budget,args.min_clip,args.max_clip,args.caption_gap,args.visual_weight,
            args.caption_offset,args.source_offset)
    if not all(map(math.isfinite,values)):
        parser.error("Numeric options must be finite.")
    if not 0.5<=args.min_clip<=args.max_clip or not args.min_clip<=args.budget:
        parser.error("Use 0.5 <= min-clip <= max-clip and budget >= min-clip.")
    if not 0<=args.visual_weight<=1 or args.caption_gap<=0 or args.source_offset<0:
        parser.error("Use visual weight in [0,1], a positive caption gap and a nonnegative source offset.")
    if args.captions and args.transcribe:
        parser.error("Choose supplied captions or transcription.")
    if args.archive_id and not re.fullmatch(r"[A-Za-z0-9_.-]+",args.archive_id):
        parser.error("The archive ID should contain only letters, digits, dots, dashes or underscores.")
    return args


def generate_reel(args,video,stage,name,sources=()):
    video=video.resolve(strict=True)
    duration,video_idx,audio_idx,subtitle_streams=video_info(video)
    # here we mark gaps between previews so clips stay within continuous footage
    breaks=[(clip.at,clip.at) for clip in sources[1:]]
    excluded=union(read_intervals(args.exclude)+breaks)
    reference=read_intervals(args.reference)
    if args.reference and (not reference or any(end>duration+0.05 for _,end in reference)):
        raise ValueError("Reference CSV must contain local highlights within the input duration.")
    cues,caption_source=load_cues(video,args.captions,subtitle_streams,duration,
                                  args.caption_offset,args.transcribe)
    if not cues:
        raise ValueError("No timed captions fall within the video. Check the caption file and offset.")
    print(f"Analyzing {duration:.1f} seconds of video and {len(cues)} caption cues.",flush=True)
    maximum=min(args.max_clip,args.budget)
    # here we build the candidate clips from the captions and use visual features to help score them
    motion,cuts=analyze_visuals(video,video_idx,duration)
    units=speech_units(cues,excluded,maximum,args.caption_gap)
    candidates=propose(units,duration,excluded,args.min_clip,maximum,motion,cuts)
    if not candidates:
        raise ValueError("No captioned intervals meet the clip settings. Check captions and exclusions, "
                         "decrease --min-clip or increase --max-clip/--caption-gap.")
    rank(candidates,units,args.visual_weight)
    segments=select(candidates,args.budget,args.visual_weight)
    reel=stage/f"{name}_reel.mp4"
    render(video,video_idx,audio_idx,segments,reel)
    actual=video_info(reel)[0]
    data,windows=manifest(args,video,duration,caption_source,segments,actual,cuts,
                          len(candidates),reference,sources)
    data["reel_file"]=reel.name
    (stage/f"{name}_reel.srt").write_text(retime(cues,windows),encoding="utf-8")
    (stage/f"{name}_segments.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    return actual,len(segments),data.get("evaluation")


def main():
    args=parse_args()
    videos=args.output.resolve()
    videos.mkdir(parents=True,exist_ok=True)

    with reserve_name(videos,output_name(args)) as name:
        output=videos/name
        with TemporaryDirectory(prefix=".reel-",dir=videos) as folder:
            work=Path(folder)
            stage=work/"result"
            stage.mkdir()
            source=args.video
            sources=[]

            if args.clips:
                source=work/f"{name}_input.mp4"
                print(f"Preparing {len(args.clips)} Archive previews.",flush=True)
                sources=join_clips(args.clips,source)

            duration,clips,evaluation=generate_reel(args,source,stage,name,sources)
            if args.clips:
                source.rename(stage/source.name)

            # here we move the finished files into the folder for this run
            stage.rename(output)

    print(f"Saved {duration:.1f}s reel with {clips} clips - {output/f'{name}_reel.mp4'}")
    if evaluation:
        print(json.dumps(evaluation))


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,EOFError,av.FFmpegError) as error:
        sys.exit(f"Error - {error}")