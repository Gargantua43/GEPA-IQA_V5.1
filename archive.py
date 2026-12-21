"""Snapshot daily outputs without moving the GEPA resume directory."""
import os, shutil, datetime, atexit
from zoneinfo import ZoneInfo
from common import save,read

def register(root,timezone):
    zone=ZoneInfo(timezone)
    archive=root.parent if root.name=='.state' else root/'by_date'
    def snapshot():
        for directory,dirs,files in os.walk(root):
            if directory==str(root):
                dirs[:]=[d for d in dirs if d!='by_date']
            for name in files:
                if name in ('lock','pause','after') or name.endswith('.tmp'):continue
                src=type(root)(directory)/name
                if not src.is_file() or src.is_symlink():continue
                stat=src.stat()
                day=datetime.datetime.fromtimestamp(stat.st_mtime,zone).date().isoformat()
                dest=archive/day/src.relative_to(root)
                if dest.exists() and (dest.stat().st_mtime_ns,dest.stat().st_size)==(stat.st_mtime_ns,stat.st_size):continue
                dest.parent.mkdir(parents=True,exist_ok=True)
                temp=dest.with_name(dest.name+'.tmp')
                shutil.copy2(src,temp);temp.replace(dest)
    atexit.register(snapshot)
    print('Daily archive:',archive/datetime.datetime.now(zone).date().isoformat(),flush=True)
    return snapshot
