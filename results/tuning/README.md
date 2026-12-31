# Tuning record

- `tuning.txt`: heuristic choice. **Its hybrid rows were produced before a bug was fixed** (the hybrid could not keep a decoy on the same host in CAN-Alloc) and must be ignored.
- `filter.csv`: hazard grid for the CAGE-4 Bayes filter.
- Hybrid margin after the fix (CAN-Alloc, 300 tuning seeds per attacker, breach probability; `used` = epochs that left the heuristic plan):

```
attacker                     L0     L1     L2   mean   used
tag                                                        
alloc hybrid margin=0.0   0.360  0.586  0.567  0.504  2.989
alloc hybrid margin=0.1   0.359  0.586  0.569  0.504  2.812
alloc hybrid margin=0.25  0.361  0.585  0.570  0.505  2.602
alloc hybrid margin=0.5   0.362  0.584  0.574  0.507  2.293
alloc hybrid margin=1.0   0.364  0.579  0.579  0.507  1.751
alloc hybrid margin=2.0   0.367  0.575  0.594  0.512  1.253
filter1                   0.360  0.560  0.589  0.503  0.000
filter2                   0.358  0.586  0.568  0.504  0.000
oracle0                   0.405  0.534  0.451  0.464  0.000
oracle1                   0.405  0.534  0.692  0.544  0.000
oracle2                   0.406  0.554  0.489  0.483  0.000
```

The margin hardly matters; the initial 0.25 was kept.
