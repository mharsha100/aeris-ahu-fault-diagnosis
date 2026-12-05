"""Link a reviewed video from both READMEs. Does not commit or publish."""
import argparse
from pathlib import Path
import shutil
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
START, END = '<!-- DEMO-START -->', '<!-- DEMO-END -->'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', help='Reviewed local MP4 or viewer-accessible HTTPS URL')
    args=parser.parse_args()
    url=urlsplit(args.video)
    hosted=url.scheme=='https'
    if hosted:
        if not url.hostname or url.username or url.password or any(c in args.video for c in '\r\n <>'):
            parser.error('Use a viewer URL without embedded credentials or spaces.')
    else:
        source=Path(args.video).expanduser().resolve()
        if not source.is_file() or source.suffix.lower()!='.mp4' or not 0<source.stat().st_size<95_000_000:
            parser.error('Choose a nonempty MP4 below 95 MB or provide a viewer-accessible HTTPS link.')
        with source.open('rb') as f:
            if b'ftyp' not in f.read(64):
                parser.error('This does not look like an MP4 container.')
        dest=ROOT/'videos/system_demo.mp4'
        if source!=dest:
            if dest.exists() and source.read_bytes()!=dest.read_bytes():
                parser.error('An existing video differs. Preserve it before replacing it.')
            if not dest.exists():
                shutil.copyfile(source,dest)
    changes={}
    for file in [ROOT/'README.md', ROOT/'videos/README.md']:
        old=file.read_text(encoding='utf-8-sig')
        if old.count(START)!=1 or old.count(END)!=1:
            parser.error('Missing or ambiguous video markers in '+str(file))
        target=args.video if hosted else ('videos/' if file.parent==ROOT else '')+'system_demo.mp4'
        block='[Watch the narrated AERIS demonstration](<'+target+'>). It covers startup, inference, feedback, backend evidence, monitoring and input rejection.'
        if file.parent==ROOT:
            block+='\n\n[Follow the demonstration step by step](videos/README.md).'
        changes[file]=old.split(START)[0]+START+'\n'+block+'\n'+END+old.split(END)[1]
    for file,content in changes.items():
        file.write_text(content,encoding='utf-8')
    print('Both video links updated. Check playback and review the diff before publishing.')


if __name__=='__main__':
    main()
