## Why one number is not enough

Accuracy is dominated by the largest class. On the MIT-BIH data about 90 percent of beats are normal, so accuracy barely moves when a model misses every supraventricular beat. Sensitivity answers whether the dangerous beats are found, and precision answers whether a flagged beat can be trusted. A useful classifier needs both for every class.

## The AAMI classes

The AAMI EC57 standard groups the beat labels of the MIT-BIH database into five classes. N holds normal and bundle branch block beats. S holds supraventricular ectopic beats, early beats that start above the ventricles. V holds ventricular ectopic beats, early beats that start in the ventricles and usually look wide and strange. F holds fusions of a ventricular and a normal beat, and Q holds paced and unclassifiable beats. The standard calls precision positive predictivity, and papers on this data report sensitivity and positive predictivity for the S and V classes above all.