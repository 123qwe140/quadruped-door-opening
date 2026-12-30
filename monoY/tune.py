from pathlib import Path
p=Path('monoY/eyes.py')
s=p.read_text().replace('if (T@(end-O))[2]<.09:return','''# Reject oblique/end-of-FOV measurements: the tip cylinder no longer
        # presents the frontal silhouette represented by this image Jacobian.
        if (T@(end-O))[2]<.14 or abs(T[2,2])>.34 or abs(T[2,1])>.16:return''')
s=s.replace('shift=np.clip(.52*np.linalg.solve(J,e),-.0025,.0025)','''step=np.linalg.solve(J,e)
            step=np.sign(step)*np.maximum(abs(step)-.00065,0.)
            shift=np.clip(.66*step,-.003,.003)''')
p.write_text(s)
