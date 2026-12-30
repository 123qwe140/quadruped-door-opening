from pathlib import Path
p=Path('monoY/patches.py')
s=p.read_text().replace('        out.append','''        # Make narrow objects span more than one row of the finest detection head.
        if w>5*h:
            tile=cv2.warpAffine(tile,np.array([[1.,0.,0.],[0.,2.6,-1.6*SIZE/2]]),(SIZE,SIZE))
            box[1]=.5+2.6*(box[1]-.5)
            box[3]*=2.6
        out.append''')
p.write_text(s)
s=Path('monoY/rebalance.py').read_text()
s=s.replace("data/%02d","tiles/%02d").replace("bay2.pt","bay3.pt").replace("bay2.onnx","bay3.onnx").replace("metric2.npz","metric3.npz")
Path('monoY/retrain.py').write_text(s)
