"""Independent within-range positions withheld from the four web presets."""
from verify_camera import trial,OUT,PRESETS,np,json
import concurrent.futures
def one(scene):
    PRESETS[0]=scene
    r=trial(('lever',0))
    r.update(test_input=scene)
    return r
if __name__=='__main__':
    rng=np.random.default_rng(45130)
    scenes=rng.uniform([-.016,.988,.056],[.018,1.057,.064],(8,3)).tolist()
    with concurrent.futures.ProcessPoolExecutor(3) as pool:
        rows=list(pool.map(one,scenes))
    (OUT/'unseen.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    print([(r['mode'],r['error_mm'],r['note']) for r in rows])
