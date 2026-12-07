export type GlossaryEntry = { term: string; short: string; long: string }

/** Plain-language explanations for training settings and curves. `short` is the tooltip line; `long` opens in the drawer. */
export const GLOSSARY = {
  epoch: {
    term: 'Epoch',
    short: 'One full pass over the training rows.',
    long: 'An epoch is one complete pass through every training row. Training for several epochs lets the model see each example more than once, which usually helps up to a point. Too few epochs leave the model underfitted; too many let it memorise the training rows, and validation loss starts to rise. Typical values are 1 to 5 for fine-tuning. On the loss chart, epochs show up as gentle steps: loss often drops a little right after each epoch boundary because the model is seeing rows again.',
  },
  batchSize: {
    term: 'Batch size',
    short: 'Rows processed together in one forward and backward pass.',
    long: 'The batch size (here the micro-batch) is how many rows the GPU handles at once. A bigger batch uses the GPU more efficiently but needs more memory, so it is limited by what fits. Lowering it is the first thing to try when a run runs out of memory; the effective batch can be kept the same by raising gradient accumulation. Typical values are 1 to 32 depending on row length. It does not change what is learned on its own, only how fast and how much memory it takes.',
  },
  gradAccum: {
    term: 'Gradient accumulation',
    short: 'Collect several small batches before each weight update.',
    long: 'Gradient accumulation adds up the learning signal from several small batches and updates the weights once, as if one large batch had been used. It lets you train with a large effective batch on a GPU that can only hold a small one. Raising it makes each update smoother but means fewer updates per epoch, so the loss curve moves in fewer, steadier steps. Typical values are 1 to 16. Effective batch equals batch size times accumulation.',
  },
  effectiveBatch: {
    term: 'Effective batch',
    short: 'Rows behind each weight update: batch size times accumulation.',
    long: 'The effective batch is the number of rows whose learning signal is combined into a single weight update. It is the batch size multiplied by gradient accumulation. Larger effective batches give steadier, less noisy updates and allow a higher learning rate, but give fewer updates per epoch. Small ones update often but noisily. Typical values for fine-tuning are 16 to 128. If you change it, consider scaling the learning rate in the same direction.',
  },
  lr: {
    term: 'Learning rate',
    short: 'How big each weight update is.',
    long: 'The learning rate sets how far the weights move on every update. Too high and the loss jumps around or becomes NaN (diverges); too low and the loss barely moves, so training is slow and may stall. Full fine-tuning usually needs small values around 1e-5 to 5e-5; LoRA tolerates larger ones around 1e-4 to 3e-4. On the loss chart, a good rate gives a smooth downward curve; a spiky or exploding curve means it is too high; a flat one means it may be too low. Laya has two: one for the encoder body and a larger one for the small head on top.',
  },
  warmup: {
    term: 'Warmup',
    short: 'Start with a tiny learning rate and ramp up.',
    long: 'Warmup raises the learning rate gradually from near zero over the first part of training, given here as a share of all steps. It protects the early updates, when the gradients are least reliable, from knocking the pretrained weights off course. Typical values are 0 to 10 percent. Too little can cause an early loss spike; too much wastes steps at a low rate. You can see it as the ramp at the start of the learning-rate chart.',
  },
  scheduler: {
    term: 'Scheduler',
    short: 'How the learning rate changes over the run.',
    long: 'The scheduler decides how the learning rate moves after warmup. Cosine decays it smoothly toward zero and is the usual default; linear drops it in a straight line; constant keeps it fixed. Decaying schedules help the model settle into a good solution at the end, which often shows as a final dip in loss. Constant is simple and useful for short checks but tends to end noisier. The learning-rate chart shows the schedule exactly.',
  },
  weightDecay: {
    term: 'Weight decay',
    short: 'A small pull that keeps weights from growing too large.',
    long: 'Weight decay shrinks the weights slightly on every update, which acts as a mild brake against overfitting. Values are small: 0 to 0.1, with 0.01 common. Higher values regularise more strongly but can underfit. The effect is subtle; you would notice it mostly as a smaller gap between training and validation loss on long runs.',
  },
  gradClip: {
    term: 'Gradient clipping',
    short: 'Cap the size of a single update so one bad batch cannot derail training.',
    long: 'Gradient clipping limits how large the combined update signal (its norm) can be on any step. If a batch produces an unusually large gradient, it is scaled down to the limit. Typical limits are 0.5 to 1.0; 0 turns it off. It prevents sudden loss spikes and NaN values. If the gradient norm on the chart sits above the limit most of the time, the learning rate is probably too high.',
  },
  maxLen: {
    term: 'Max length',
    short: 'Longest input, in tokens; longer rows are cut.',
    long: 'Max length is the number of tokens kept from each row. Anything longer is truncated, so the end of long rows is lost. Raising it keeps more of long rows but uses much more memory and time, because cost grows with length. Pick a value that covers the 95th percentile length shown in the data checks. Typical values are 256 to 2048. Too small a value can quietly remove the part of the input the answer depends on.',
  },
  precision: {
    term: 'Precision (bf16)',
    short: 'Number format used for maths. bf16 is faster and uses half the memory.',
    long: 'Precision is the number format the model computes in. bf16 (brain float 16) uses half the memory of fp32 and runs much faster on modern GPUs while keeping the wide numeric range that makes training stable. fp32 is slower and uses twice the memory but is the most exact; it is only worth it when debugging odd numeric behaviour. For nearly all fine-tuning bf16 is the right choice.',
  },
  gradCheckpointing: {
    term: 'Gradient checkpointing',
    short: 'Trade some speed for much lower memory.',
    long: 'Gradient checkpointing saves memory by not storing every intermediate result of the forward pass and recomputing them when needed during the backward pass. It typically cuts activation memory a lot for around 20 to 30 percent more time. Turn it on when the memory estimate is tight or a run runs out of memory; turn it off when there is lots of room and speed matters. It does not change what the model learns.',
  },
  valSplit: {
    term: 'Validation split',
    short: 'Share of rows held back to check progress honestly.',
    long: 'The validation split is the share of the training rows kept aside and never learned from. The model is scored on them during training, so you can tell real learning from memorising. Typical values are 2 to 10 percent. Too small makes validation numbers noisy; too large takes away training data. Rows with the same prompt are kept on the same side, so a validation row is never a copy of a training row. It is separate from the Test and Gold splits used to judge the finished model.',
  },
  overfitting: {
    term: 'Overfitting',
    short: 'Learning the training rows by heart instead of the task.',
    long: 'Overfitting means the model gets better on the rows it trains on but worse on rows it has not seen. On the curves it appears as training loss still falling while validation loss flattens and then rises. Remedies are fewer epochs, a lower learning rate, more data, more weight decay or dropout, or early stopping with the best checkpoint kept. A small amount of gap between the two curves is normal; a growing one is the warning sign.',
  },
  underfitting: {
    term: 'Underfitting',
    short: 'Not learning enough: loss stays high on both curves.',
    long: 'Underfitting means the model has not learned the task well, even on the rows it trained on. Both training and validation loss stay high or flatten early. Typical causes are too few epochs, a learning rate that is too low, too little capacity (for LoRA, a low rank), or data whose labels do not follow a learnable pattern. Try more epochs, a higher learning rate, or a higher rank.',
  },
  evalEvery: {
    term: 'Validation check interval',
    short: 'How often progress is scored on the held-back rows.',
    long: 'Every so often training pauses to score the validation rows and record the result. The interval is counted in weight updates (steps); 0 means once at the end of each epoch, which is a good default. Checking more often gives a finer view of the curve, and lets early stopping and the best checkpoint react sooner, but each check costs time. On the loss chart each check is one validation point.',
  },
  earlyStopping: {
    term: 'Early stopping',
    short: 'Stop when validation stops improving.',
    long: 'Early stopping ends training when validation has not improved for a set number of checks in a row (the patience). It saves time and guards against overfitting, because training halts near the best point instead of running on. A patience of 0 turns it off. Typical patience is 2 to 3 checks. Too small a patience can stop on a temporary dip; too large wastes time. It works best together with saving the best checkpoint.',
  },
  checkpoint: {
    term: 'Checkpoint',
    short: 'A saved copy of the model at one point in training.',
    long: 'A checkpoint is a snapshot of the weights saved during training. You can resume an interrupted run from the last one, or keep the best-scoring one rather than the final state. Choosing to keep the best protects you from overfitting late in the run; keeping the last is simpler and fine for short runs. Checkpoints take disk space roughly equal to the model size, or a small fraction of it for LoRA.',
  },
  seed: {
    term: 'Seed',
    short: 'A number that fixes the random choices, so a run can be repeated.',
    long: 'The seed fixes the random choices in a run: how rows are shuffled and which rows go to validation. With the same seed, data and settings you should get nearly the same result. Changing it shows how much the outcome depends on luck. If a small improvement disappears with a different seed, it was noise. Any whole number works.',
  },
  fullFinetune: {
    term: 'Full fine-tune',
    short: 'Update every weight in the model.',
    long: 'A full fine-tune changes all of the model weights. It can reach the highest quality and produces a standalone model, but it needs memory for the weights, their gradients and optimizer state, several times the size of the model itself. That is why it is offered for Laya and for chat models up to about one billion parameters. It also carries more risk of overfitting and of forgetting general skills. It needs a lower learning rate than LoRA.',
  },
  lora: {
    term: 'LoRA',
    short: 'Train small add-on layers instead of the whole model.',
    long: 'LoRA (low-rank adaptation) freezes the original weights and learns small extra matrices added to chosen layers. Only a small fraction of the parameters is trained, so memory use, time and file size drop sharply, and quality is often close to a full fine-tune for focused tasks. The result can stay as a separate adapter or be merged into the base weights. Its strength is controlled by rank and alpha.',
  },
  rank: {
    term: 'Rank',
    short: 'Size of the LoRA add-on: higher can learn more.',
    long: 'Rank is the width of the small matrices LoRA learns. A higher rank gives the add-on more capacity and more trainable parameters, using more memory; a lower rank is lighter but may underfit a hard task. Typical values are 8 to 64, with 16 a solid start. Raising it past what the task needs gives little benefit and can overfit.',
  },
  alpha: {
    term: 'Alpha',
    short: 'Scale of the LoRA update; usually about twice the rank.',
    long: 'Alpha scales how strongly the LoRA add-on affects the model: the effective scale is alpha divided by rank. A common choice is alpha equal to twice the rank. Raising alpha makes the add-on act stronger, similar to a higher learning rate; lowering it makes it gentler. If you change the rank, adjust alpha to keep the ratio unless you mean to change the strength.',
  },
  dropout: {
    term: 'Dropout',
    short: 'Randomly switch off part of the add-on while training.',
    long: 'Dropout randomly ignores a share of the LoRA values on each step, which makes the model rely less on any single one and reduces overfitting. Typical values are 0 to 0.1. Raise it a little if validation loss rises early; lower it to 0 for very small adds or if the model underfits. It is only active while training.',
  },
  targets: {
    term: 'Target layers',
    short: 'Which layers of the model get a LoRA add-on.',
    long: 'Target layers choose where LoRA adds its small matrices. All linear layers is the usual choice and gives the add-on the most reach. Listing only some layers (for example the attention projections) is lighter but can limit how much the model can change. Use the default unless you have a reason to restrict it.',
  },
  merge: {
    term: 'Merge',
    short: 'Fold the LoRA add-on into the model weights at the end.',
    long: 'Merging adds the learned LoRA matrices into the base weights, producing one ordinary model that can be served and scored like any other, with no extra step and no speed cost. Not merging keeps only the small adapter file, which is tiny but has to be loaded on top of the base model. The adapter is always kept; merging only decides whether a full model is also written.',
  },
  loss: {
    term: 'Loss',
    short: 'The training error. Lower is better.',
    long: 'Loss measures how wrong the model is on the rows it sees; training tries to make it smaller. Training loss is computed on the rows being learned and validation loss on held-back rows. A healthy run shows both falling and then levelling out. Loss that stays flat means little learning; loss that jumps to very large numbers or NaN means the learning rate is too high. The exact scale depends on the task, so compare a run with itself, not with unrelated runs.',
  },
  perplexity: {
    term: 'Perplexity',
    short: 'How surprised the model is by the text; lower is better.',
    long: 'Perplexity is the loss turned into a more intuitive number: it is the exponential of the loss. A perplexity of 3 means the model is, on average, about as unsure as choosing between 3 equally likely options at each step. A perfect model would score 1. It is helpful for comparing runs on the same data, but it says little about the final score on your task, so always check the score too.',
  },
  calibration: {
    term: 'Calibration',
    short: 'Make confidence match how often the model is right.',
    long: 'Calibration adjusts how confident the model sounds so that when it says 80 percent it is right about 80 percent of the time. Laya does this at the end of training by fitting a temperature on rows that were never used for learning. Without it, a model trained to a high accuracy often becomes overconfident. It does not change which answer is picked, only the confidence attached to it.',
  },
  temperature: {
    term: 'Temperature',
    short: 'A divisor that makes confidence softer or sharper.',
    long: 'Temperature divides the model scores before they are turned into probabilities. Above 1 spreads the probability out (less confident); below 1 concentrates it (more confident). In Laya, the temperature is fitted after training so that confidence matches accuracy on calibration rows. It never changes the top answer, only how sure the model claims to be.',
  },
  noise: {
    term: 'Exploration noise',
    short: 'Random jitter added to the model scores so it tries other answers.',
    long: 'Laya learns by trying slightly different answers and reinforcing the ones that turn out right. Exploration noise is the size of the random jitter added to its scores for that. It starts high to explore widely and is lowered to the end value as training goes on, so the model settles. Too much noise makes learning erratic; too little means it never tries alternatives. The defaults reproduce the lab fit; change them with care.',
  },
  groupSize: {
    term: 'Group size',
    short: 'How many noisy attempts are made for each row.',
    long: 'For every training row, Laya makes this many noisy attempts and compares them to each other to see which choices were better than average. A larger group gives a steadier learning signal but costs proportionally more time. Typical values are 2 to 8. Very small groups give noisy comparisons.',
  },
  calibRows: {
    term: 'Calibration rows',
    short: 'Rows set aside to fit confidence after training.',
    long: 'Calibration rows are held out of learning and used afterwards to fit the temperature. More rows give a more reliable confidence fit but remove rows from training. Rows whose prompt also appears in training are dropped from this set, so the fit is honest. A few hundred is typical; at least 100 is a sensible floor.',
  },
  imbalance: {
    term: 'Label imbalance',
    short: 'Some answers are much more common than others.',
    long: 'Label imbalance means the dataset has many examples of some labels and few of others. A model can then score high accuracy just by favouring the common labels while failing the rare ones. Look at the per-label results, not only the overall score. Remedies include collecting more of the rare labels, trimming the common ones, or judging the result with a metric that treats every label equally.',
  },
  leakage: {
    term: 'Data leakage',
    short: 'Rows used for training also appear in test or gold.',
    long: 'Data leakage means the same prompt appears in training and in a split used for judging the model. The model can then score well by remembering the answer, so the result looks better than it really is. The data checks count prompts shared between training and each judging split. Any non-zero count is worth fixing in the dataset before trusting the score.',
  },
  trainableParams: {
    term: 'Trainable parameters',
    short: 'How many weights are actually updated.',
    long: 'Trainable parameters are the numbers that training changes. A full fine-tune updates all of them, often hundreds of millions or billions. LoRA updates only the add-on matrices, typically under 1 percent of the total. Fewer trainable parameters mean less memory, a faster run and a smaller saved file, and also less capacity to change the model.',
  },
  recipe: {
    term: "Data recipe",
    short: "The cleaning steps applied to the rows before training.",
    long: "A recipe is the list of fixes applied to the dataset before the model learns from it: dropping empty rows, removing repeats, resolving conflicting labels, balancing classes, and so on. The original dataset is never changed; the recipe runs each time on a copy. The default recipe keeps every row exactly as it is. The recipe is saved with the run, together with a report of how many rows each fix removed, so the result can be explained and repeated.",
  },
  exactDuplicates: {
    term: "Exact duplicates",
    short: "Rows with the same prompt and the same label.",
    long: "Exact duplicates are rows that repeat word for word. They make the model see some examples more often than others, and when copies land on both sides of the training and validation split they make validation look better than it is. Keeping one copy is usually safe. Keeping a limited number of copies is a middle road when repeats carry meaning, for example a very common request.",
  },
  nearDuplicates: {
    term: "Near-duplicates",
    short: "Rows that differ only in case, spacing, digits or placeholders.",
    long: "Near-duplicates are rows that are the same sentence with small changes: capital letters, extra spaces, different numbers, or a different {{placeholder}} value. Templated datasets are full of them. They add little new information and inflate the apparent size of the data. Keeping one row per group removes the repetition but also removes legitimate variety, so look at the examples first.",
  },
  conflictingLabels: {
    term: "Conflicting labels",
    short: "The same prompt appears with different labels.",
    long: "When one prompt carries two or more different labels, the data contradicts itself and the model cannot learn a single right answer. You can drop every row of such a prompt, or keep only the most common label. Dropping is the safer choice when the conflicts look like mistakes; keeping the most common label keeps more rows when one label is clearly the usual one.",
  },
  overlapRemoval: {
    term: "Overlap with test or gold",
    short: "Remove training rows whose prompt is also in the test or gold split.",
    long: "If a training prompt also appears in the Test or Gold split, the model can score well by remembering it. Removing those rows from training, and only from training, makes the score an honest measure. The Test and Gold splits themselves are never changed.",
  },
  oversampling: {
    term: "Oversampling",
    short: "Repeat rows of small classes so they count more.",
    long: "Oversampling raises small classes toward the typical class size by repeating their rows, up to a limit. It helps the model pay attention to rare labels without throwing data away. The cost is that repeated rows can be memorised. Validation rows are never oversampled, so the check stays honest.",
  },
  undersampling: {
    term: "Undersampling (capping)",
    short: "Cut large classes down to a multiple of the smallest class.",
    long: "Capping limits each class to a chosen number of times the size of the smallest class. It evens out the labels and shortens the run, but it throws away rows from the common classes. A larger ratio keeps more data and balances less.",
  },
  classWeights: {
    term: "Class weights",
    short: "Make mistakes on rare labels cost more.",
    long: "With balanced class weights, the loss counts a mistake on a rare label more heavily than one on a common label, in proportion to how rare it is. The rows are not changed. It is an alternative to oversampling that uses no extra rows. Only available for Laya models.",
  },
  labelSmoothing: {
    term: "Label smoothing",
    short: "Soften the right answer a little so the model is less overconfident.",
    long: "Label smoothing trains against a slightly softened target, for example 0.9 for the right label instead of 1.0. It reduces overconfidence and can help when some labels are noisy. A small value such as 0.05 to 0.1 is typical. Too much blurs the signal. Only available for Laya models.",
  },
  layerFreezing: {
    term: "Layer freezing",
    short: "Keep the first layers of the model fixed and train the rest.",
    long: "Freezing the first N encoder layers leaves them unchanged and trains only the layers after them plus the head. It is faster, uses less memory, and keeps the general knowledge of the early layers, at the cost of less room to adapt. A very large number freezes the whole encoder so only the head learns. Only available for Laya models.",
  },
  optimizer: {
    term: "Optimizer",
    short: "The rule that turns the learning signal into weight updates.",
    long: "AdamW is the usual choice: reliable and well understood. Adafactor keeps less state per weight, so it uses less memory, and can be a good alternative for large models, though it can be touchier about the learning rate. Change it only if memory is tight or you want to compare.",
  },
  adamBeta2: {
    term: "Adam beta2",
    short: "How long AdamW remembers past gradient sizes.",
    long: "Beta2 sets how slowly AdamW forgets the size of recent updates. Values close to 1, such as 0.999, give a steady scale; lower values like 0.95 react faster, which can help with noisy or short runs. It applies to AdamW only.",
  },
  rslora: {
    term: "rsLoRA",
    short: "A scaling for LoRA that keeps larger ranks stable.",
    long: "Rank-stabilised LoRA changes how the add-on is scaled so that raising the rank keeps working instead of the updates shrinking. It matters mainly at higher ranks. Leave it off for small ranks unless you are comparing.",
  },
  targetModules: {
    term: "Target modules",
    short: "Which layers of the model get a LoRA add-on.",
    long: "LoRA adds small trainable matrices to chosen layers. Attention covers the layers that decide which words relate to which. MLP covers the larger feed-forward layers. All linear covers both and learns the most, using more memory. You can also list layer names yourself, separated by commas.",
  },
  stopMetric: {
    term: "Stopping metric",
    short: "What early stopping and the best checkpoint are judged on.",
    long: "Validation loss is smooth and available at every check. Validation score is the task score, for example accuracy, which is what you care about but moves in jumps and is noisier on small validation sets. Pick the score if it is what you will be judged on.",
  },
  minDelta: {
    term: "Minimum improvement",
    short: "How much better a check must be to count.",
    long: "An improvement smaller than this value does not reset the patience counter. A small positive value stops runs that creep along without really improving. 0 counts any improvement.",
  },
  lrRangeTest: {
    term: "Learning-rate range test",
    short: "A short run that sweeps the learning rate to find a good one.",
    long: "The test trains for a short while while raising the learning rate steadily from tiny to large, and records the loss. The best rate sits where the loss falls fastest, before it turns up. The suggested value is a good starting point, not a guarantee. Nothing is saved from the test.",
  },
  experiment: {
    term: "Experiment",
    short: "Several runs that differ in a few settings, run one after another.",
    long: "An experiment runs the same setup several times with a few settings changed, so the results can be compared side by side. Runs go one at a time because each needs the whole GPU. Stopping the experiment stops the current run and cancels the rest.",
  },
  gridVsSeeds: {
    term: "Variations and seeds",
    short: "Try values of a setting, or repeat the same run with different seeds.",
    long: "Trying variations runs every combination of the values you give, so two settings with three values each make nine runs. Repeating with seeds runs the identical setup with different random seeds, to see how much the result moves by chance alone.",
  },
  seedVariance: {
    term: "Seed variance",
    short: "How much results change from luck alone.",
    long: "Training involves randomness: the order of rows, the starting values of new layers. Two runs with identical settings but different seeds give slightly different scores. If the gap between two settings is smaller than that spread, it may just be luck. Repeating with several seeds measures the spread.",
  },
  learningCurve: {
    term: "Learning curve",
    short: "The same run on more and more of the data, to see if more data still helps.",
    long: "A learning curve trains the same setup on growing slices of the training rows (for example 10%, 25%, 50% and all of them) and plots the score against the number of rows. The rows held back for checking stay the same for every slice, so the scores are comparable. If the score is still climbing at the end, more data is likely worth collecting; if it has levelled off, effort is better spent elsewhere.",
  },
  diminishingReturns: {
    term: "Diminishing returns",
    short: "Each extra batch of data helps less than the one before.",
    long: "Early rows teach a model a lot; later ones mostly repeat what it already knows. On a learning curve this shows as the line flattening. The verdict calls the curve flattening when the last step added under 1 point, or less than half the gain per row of the step before it.",
  },
  tunedStart: {
    term: "Start from a tuned model",
    short: "Continue training a model you already trained.",
    long: "Any model in your list can be the starting point, including ones this lab trained. Training on top of a tuned model builds on what it learned. The new model keeps a record of where it came from. Keep the same task, or the earlier learning may be overwritten.",
  },
  preset: {
    term: "Preset",
    short: "A saved set of training settings.",
    long: "A preset stores the learning settings, the data recipe, the extra data and the after-training choices, so you can reuse them. It does not store the model, the dataset or the name, so it can be loaded into any new run.",
  },
  keepCheckpoints: {
    term: "Keep checkpoints",
    short: "Whether to keep every saved checkpoint or only the best.",
    long: "Checkpoints are saved copies of the model during training. Keeping all of them lets you go back to any point but can use a lot of disk. Keeping the best one saves space. You can also clean checkpoints from a finished run later.",
  },
  mergeVsAdapter: {
    term: "Merge or adapter only",
    short: "Fold the LoRA add-on into the model, or keep it separate.",
    long: "Merging writes a full model that works anywhere. Keeping only the adapter saves a small file that must be loaded on top of the base model. Merging is simpler to serve; adapter only is lighter to store and share.",
  },
  autoEvaluate: {
    term: "Score automatically",
    short: "Score the new model against the base when training finishes.",
    long: "When set, the lab scores the base model and the tuned model on the Test or Gold split as soon as the run succeeds, and the verdict is ready when you come back. The split must exist for the dataset.",
  },
  classPrecision: {
    term: "Precision (per class)",
    short: "Of the rows the model gave this label, the share that really had it.",
    long: "Precision for a label counts every row the model put under that label and asks how many of them belong there. 0.9 means 9 in 10 of its picks for the label were right. Low precision means the model uses the label too freely and pulls in rows from other labels.",
  },
  classRecall: {
    term: "Recall",
    short: "Of the rows that really have this label, the share the model found.",
    long: "Recall for a label takes every row whose correct answer is that label and asks how many the model got. 0.9 means it found 9 in 10. Low recall means rows of this label are being sent somewhere else; the list of mix-ups shows where they go.",
  },
  classF1: {
    term: "F1",
    short: "One number that balances precision and recall for a label.",
    long: "F1 combines precision and recall into one score from 0 to 1. It is only high when both are high, so a label the model overuses or one it misses both score low. The table is sorted by the tuned model's F1, weakest label first.",
  },
  macroF1: {
    term: "Macro-F1",
    short: "The average F1 over all labels, each label counting the same.",
    long: "Macro-F1 averages the F1 of every label without weighting by how many rows each has. Accuracy is dominated by the common labels; macro-F1 shows whether rare labels are handled too. If accuracy is high but macro-F1 is low, some small labels are doing badly.",
  },
  confusion: {
    term: "Confused labels",
    short: "Which correct label the model most often swaps for which wrong one.",
    long: "Each line counts the scored rows whose correct label is on the left but which the tuned model gave the label on the right. Frequent mix-ups often point at labels that overlap in meaning, unclear training rows, or too few examples of one side. \"No clear label\" means the answer was not one of the labels.",
  },
  stratifiedSplit: {
    term: "Stratified split",
    short: "Hold back the same mix of labels as the training rows.",
    long: "A stratified split picks validation rows label by label, so each label has the same share in validation as in training, and every label with at least two different prompts gets at least one validation row. A random split can miss a rare label entirely, and then validation says nothing about it. Rows with the same prompt still stay on the same side. It applies to tasks with a fixed set of labels.",
  },
  baseline: {
    term: "Baseline",
    short: "A simple model's score that the trained model has to beat.",
    long: "A baseline is what a cheap, simple method scores on the same rows. It tells you what a score means: 90% sounds good, but not if always guessing the most common label already gets 88%. If a trained model barely beats the baselines, the extra time and cost may not be worth it.",
  },
  naiveBayes: {
    term: "Naive Bayes",
    short: "A quick model that guesses the label from which words appear.",
    long: "Naive Bayes counts how often each word appears with each label in the training rows, then picks the label whose words best match a new prompt. It ignores word order and meaning, and it learns in seconds on the CPU. When it already scores very high, the labels follow from keywords, and a large model may not add much.",
  },
  majorityClass: {
    term: "Majority class",
    short: "Always guess the most common label.",
    long: "The majority-class baseline gives every row the label that is most common in the training rows. Its score equals that label's share of the validation rows. Any useful model has to beat it; on uneven data it can look surprisingly high.",
  },
  evalSuite: {
    term: "Benchmark",
    short: "Several models scored on the same datasets, ranked on one leaderboard.",
    long: "A benchmark scores each chosen model on the same datasets and split. The lab's vLLM server holds one GPU model at a time, so it loads each of those once; Ollama and endpoint models need no loading. When the eval needs a judge, the judge runs once at the end and grades every saved answer. Every model and dataset pair becomes an ordinary run you can open, compare and re-judge.",
  },
  judgeModel: {
    term: "Judge model",
    short: "A model that grades other models' answers with a fixed rubric.",
    long: "Some qualities, such as whether an answer is faithful to its sources or well written, have no exact right answer to match. A judge model reads each answer with a versioned rubric and scores it. Scores depend on the judge and the rubric, so the lab records both on every run and only compares runs judged the same way. Avoid using a candidate as its own judge: models tend to rate their own answers higher.",
  },
  toolCalling: {
    term: "Tool calling",
    short: "Whether the model picks the right function and fills in its arguments.",
    long: "In a tool-calling eval each request comes with a list of functions described by JSON schemas. The model must call the right ones with the right arguments, sometimes several at once, and call nothing when no function fits. Native mode lets the server parse the model's calls (set serve.tool_parser on the model card); prompt mode describes the tools in the prompt and asks for a JSON list of calls.",
  },
  irrelevance: {
    term: "Irrelevance accuracy",
    short: "How often the model calls nothing when no tool fits the request.",
    long: "Some requests, such as asking for a poem, have no matching tool. A good agent answers or declines instead of forcing a call. Irrelevance accuracy is the share of those requests where the model made no call. A model that scores well on calls but low here will trigger actions nobody asked for.",
  },
  faithfulness: {
    term: "Faithfulness",
    short: "Share of the answer's claims that the retrieved passages support.",
    long: "Faithfulness breaks the answer into short factual claims and asks the judge whether the retrieved passages support each one. It is supported claims over all claims. Low faithfulness means the model is adding facts that are not in its sources, which is the usual sign of hallucination in a RAG system, even when the added facts happen to be true.",
  },
  answerRelevancy: {
    term: "Answer relevancy",
    short: "Whether the answer addresses the question that was asked.",
    long: "Answer relevancy asks the judge how directly and completely the answer responds to this exact question, scored 1 to 5 and mapped to 0 to 1. It does not check truth. An answer can be perfectly faithful and still irrelevant, for example by quoting a passage that does not answer the question.",
  },
  contextPrecision: {
    term: "Context precision",
    short: "Whether the useful passages came first among those retrieved.",
    long: "Context precision looks at the retrieved passages in order and marks which ones help answer the question. It rewards rankings that put the useful passages first. It measures the retriever, not the model: a low value means the model had to dig through noise to find the answer.",
  },
  contextRecall: {
    term: "Context recall",
    short: "Share of the reference answer that the retrieved passages contain.",
    long: "Context recall splits the reference answer into statements and checks how many the retrieved passages support. If recall is low, the model could not have answered fully from its context, so a weak answer is a retrieval problem rather than a generation problem.",
  },
  answerCorrectness: {
    term: "Answer correctness",
    short: "How closely the answer's facts match the reference answer.",
    long: "Answer correctness compares the answer with the reference fact by fact: facts both state, extra facts in the answer, and facts the answer leaves out. The score is an F1 over those counts. Unlike faithfulness it needs a reference answer, and unlike token overlap it does not reward copying words.",
  },
  rubricScore: {
    term: "Rubric score",
    short: "The judge's mean score across the named criteria, 0 to 1.",
    long: "For open-ended writing the judge scores each response from 1 to 5 on named criteria, such as accuracy, clarity or instruction following, with a one-line reason for each. The rubric score is the mean, mapped to 0 to 1. Rows can bring their own criteria, so an email task can be judged on tone while an explanation is judged on accuracy.",
  },
  winRate: {
    term: "Win rate",
    short: "How often the judge prefers the model's answer to the reference answer.",
    long: "The judge sees the model's answer and the reference answer side by side and picks the better one, or a tie. It is asked twice with the order swapped, because judges favour whichever answer comes first. A win scores 1 and a tie 0.5. A win rate near 0.5 means the model writes about as well as the reference.",
  },
} satisfies Record<string, GlossaryEntry>

export type GlossaryId = keyof typeof GLOSSARY

export const glossaryEntries = (): Array<GlossaryEntry & { id: GlossaryId }> =>
  (Object.keys(GLOSSARY) as GlossaryId[]).map((id) => ({ id, ...GLOSSARY[id] }))
