import sys, time, warnings, collections
warnings.filterwarnings("ignore")
from nuga.validations import (grassmann_space, euclidean_space, euclidean_subspace, euclidean_bivector, euclidean_similitude,
  canonical_space, canonical_subspace, canonical_bivector, canonical_similitude,
  sylvester_space, sylvester_subspace, sylvester_bivector, sylvester_similitude,
  witt_space, witt_subspace, witt_bivector, witt_similitude)
from nuga.validations.canonical_spaces import get_spaces as cget
from nuga.validations.sylvester_spaces import get_spaces_for
from nuga.validations.witt_spaces import get_spaces as wget
T=int(sys.argv[1]); dims=[int(x) for x in sys.argv[2].split(',')]
fams={
 'euclidean': [(m, lambda n,c: [c(n,T)]) for m in (grassmann_space.GrassmannSpaceAccuracyEvaluator, euclidean_space.EuclideanSpaceAccuracyEvaluator, euclidean_subspace.EuclideanSubspaceAccuracyEvaluator, euclidean_bivector.EuclideanBivectorAccuracyEvaluator, euclidean_similitude.EuclideanSimilitudeAccuracyEvaluator)],
 'canonical': [(m, lambda n,c: [c(s,name,T) for name,s in cget(n,n,42)]) for m in (canonical_space.CanonicalSpaceAccuracyEvaluator, canonical_subspace.CanonicalSubspaceAccuracyEvaluator, canonical_bivector.CanonicalBivectorAccuracyEvaluator, canonical_similitude.CanonicalSimilitudeAccuracyEvaluator)],
 'sylvester': [(m, lambda n,c: [c(ts,T) for ts in get_spaces_for(n,42)]) for m in (sylvester_space.SylvesterSpaceAccuracyEvaluator, sylvester_subspace.SylvesterSubspaceAccuracyEvaluator, sylvester_bivector.SylvesterBivectorAccuracyEvaluator, sylvester_similitude.SylvesterSimilitudeAccuracyEvaluator)],
 'witt': [(m, lambda n,c: [c(s,name,T) for name,s in wget(n,n)]) for m in (witt_space.WittSpaceAccuracyEvaluator, witt_subspace.WittSubspaceAccuracyEvaluator, witt_bivector.WittBivectorAccuracyEvaluator, witt_similitude.WittSimilitudeAccuracyEvaluator)],
}
only=sys.argv[3].split(',') if len(sys.argv)>3 else list(fams)
for fam in only:
    for cls,mk in fams[fam]:
        t=time.time(); tot=0; fails=collections.Counter()
        for n in dims:
            for e in mk(n,cls):
                tot+=len(e.run_full_benchmark())
                for f in e.failures(): fails[f.name[:70]]+=1
        print(f"{cls.__name__:45s} lines={tot:6d} fail={sum(fails.values()):4d} {time.time()-t:6.0f}s", flush=True)
        for k,v in fails.most_common(): print("     ",v,k, flush=True)
