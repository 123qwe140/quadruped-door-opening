import glob,json,sys,collections
rows=[json.load(open(i)) for i in sorted(glob.glob('monoY/'+sys.argv[1]+'/normal*.json'))]
print(len(rows),collections.Counter(r['status'] for r in rows))
for r in rows[:3]+[x for x in rows if x['status']!='ok'][:5]:
    s=r['config']['slot']*1.55
    def diff(key):
        t=r.get(key)
        if t:return round(t[0]*1000,1),round((t[1]-s)*1000,1)
    print(r['name'],r['status'],diff('first'),diff('offset'),r.get('residual'),r.get('step'),r.get('trace','')[-105:])
