import argparse
import json
from .core import Settings, analyze, demo, METHODS

def main():
    parser=argparse.ArgumentParser(prog="blob-analyze")
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("gui")
    d=sub.add_parser("demo")
    d.add_argument("video")
    a=sub.add_parser("analyze")
    a.add_argument("video")
    a.add_argument("csv")
    a.add_argument("--config")
    a.add_argument("--annotated",help="Output AVI (MJPG)")
    a.add_argument("--start",type=int,default=0)
    a.add_argument("--end",type=int)
    a.add_argument("--seeds",help="JSON list of [x,y] initial clicks")
    a.add_argument("--overrides",help="JSON file mapping frame to marker ID to blob index (0-based)")
    for name,typ in [("threshold",int),("min-radius",float),("max-radius",float),("max-move",float),("reid-distance",float),("radius-tolerance",float)]:
        a.add_argument("--"+name,type=typ)
    for name in ("dark","otsu","reid","partial-output","kalman"):
        a.add_argument("--"+name,action=argparse.BooleanOptionalAction,default=None)
    a.add_argument("--method",choices=METHODS)
    a.add_argument("--roi",type=int,nargs=4)
    args=parser.parse_args()
    if args.command=="gui":
        from .gui import main as gui
        gui()
    elif args.command=="demo":
        demo(args.video)
    else:
        opts=json.load(open(args.config,encoding="utf-8")) if args.config else {}
        for name in Settings.__dataclass_fields__:
            value=getattr(args,name,None)
            if value is not None:
                opts[name]=value
        overrides={}
        if args.overrides:
            with open(args.overrides,encoding="utf-8") as f:
                overrides={int(k):{int(i):j for i,j in v.items()} for k,v in json.load(f).items()}
        rows=analyze(args.video,args.csv,Settings(**opts),args.start,args.end,
                     json.loads(args.seeds) if args.seeds else None,args.annotated,overrides=overrides)
        print(f"{len(rows)} frames -> {args.csv}")

if __name__=="__main__":
    main()
