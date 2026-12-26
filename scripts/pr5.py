"""Локальное управление прототипом. Запускается из корня проекта."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.registry import switch,train
from src.service import dump,ingest,init


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--db',default='runtime/service.sqlite')
    p.add_argument('--registry',default='runtime/registry')
    s=p.add_subparsers(dest='action',required=True)
    u=s.add_parser('update')
    u.add_argument('file')
    for x in ('init','train','promote','rollback'):
        s.add_parser(x)
    a=p.parse_args()
    if a.action=='init':
        init(a.db)
        result={'status':'ready','db':a.db}
    elif a.action=='update':
        result=ingest(a.file,a.db,a.registry)
    elif a.action=='train':
        result=train(a.db,a.registry)
    else:
        result=switch(a.registry,a.action)
    print(dump(result))
    return 2 if result.get('status') in ('rejected','error') else 0


if __name__=='__main__':
    raise SystemExit(main())
