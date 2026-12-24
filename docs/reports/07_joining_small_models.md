# 7. Do small models, joined together, beat one bigger model?

**Short answer: no, but they come close with 40% of the parameters.** Two small models joined side by
side (72,342 parameters) end up within 0.03 px of one model 2.5 times their size, and they learn
to name shapes sooner. On shapes of 64 px and more the bigger one stays ahead. But given enough of the
right training, every model here solves the task, even a single one of 46,350 parameters.

**The surprise was how they share the work.** We expected one branch to handle small shapes
and the other large ones. Instead one finds the shape and the other names it.

![Shapes named wrong for three models under four kinds of training. With 1,500 epochs and a shrinking learning rate all nine runs are far under the 1% line. With 500 epochs and a shrinking learning rate only the joined model's three runs are](images/07_joined_vs_single.png)

## The question

Small shapes and large shapes ask for different things. A shallow network is good at fine
detail but cannot see across a large shape ([report 2](02_how_far_a_model_sees.md)); a deep one
can. So instead of one bigger network, why not two small ones, each suited to one job?

## How the joining works

Both networks ("branches") look at the whole image on their own, and each produces a small map with 8 values per
position. The two maps are stacked (concatenated) into one with 16 values per position, and a tiny layer (390
parameters, including the final outputs) mixes them into one answer:

```text
            ┌─ shallow branch: 8 wide, depth 4 (sees 47-63 px) ──┐
  image ────┤                                                    ├── stack ── mix ── map, offset, name
            └─ deep branch: 8 wide, depth 6 (sees 191-255 px) ───┘
```

There is no vote, as in an *ensemble*, and no switch, as in a *mixture of experts*. The mixing layer learns what to
take from each branch.

## What was run

The joined model against two single ones: its own deep branch alone (46,350 parameters) and a
network twice as wide (184,086). We could not make a single model of exactly 72,342 parameters,
because widths come in steps of 8, so the two singles sit on either side.

Each was trained from scratch on 1,000 newly generated images per epoch, with Adam at 1e-3, for 500 or 1,500 epochs.
The learning rate was either kept steady or shrunk smoothly to zero (cosine decay). Three seeds each. Everything is
scored on the same 10,000 images per size group, generated after the last of these models was trained.

"Solved" means a median error of 2 px or less **and** at least 99% named correctly, in all four
size groups.

## Results

| Runs that solved the task | One small<br>46,350 | Two joined<br>72,342 | One bigger<br>184,086 |
|---|:---:|:---:|:---:|
| 500 epochs, steady learning rate | 0 of 3 | 0 of 3 | 0 of 3 |
| 1,500 epochs, steady | not run | **3 of 3** | 1 of 3 |
| 500 epochs, shrinking | 0 of 3 | **3 of 3** | 0 of 3 |
| 1,500 epochs, shrinking | **3 of 3** | **3 of 3** | **3 of 3** |

Median center error after the best training (1,500 epochs, shrinking), mean and spread over
three seeds:

| | Parameters | 20-40 px | 40-64 px | 64-96 px | 96-128 px |
|---|---:|---:|---:|---:|---:|
| One small | 46,350 | 0.40 ± 0.05 | 0.31 ± 0.03 | 0.30 ± 0.03 | 0.37 ± 0.03 |
| **Two joined** | 72,342 | **0.27 ± 0.00** | **0.21 ± 0.01** | **0.21 ± 0.01** | **0.28 ± 0.00** |
| One bigger | 184,086 | 0.26 ± 0.01 | 0.20 ± 0.01 | 0.19 ± 0.01 | 0.25 ± 0.01 |

All nine name at least 99.7% of the smallest shapes correctly, and practically all of the others.

### Who does what?

We tested three things in the finished models.

**1. Where: silence one branch.** This is an *ablation*. We replace its output with its own average, so that it says
the same thing for every image, and see where the point lands. **2. What: read the names from one branch.** We take
the 8 numbers a branch gives at the shape's true center and fit the simplest possible reader, a single linear layer (a
*linear probe*), to turn them into a name. If it fails, the name is not in there.

![Left: the deep branch alone finds shapes to within 1 px, while the shallow branch alone is 4 to 63 px off. Right: names can be read from the shallow branch almost perfectly, and from the deep branch hardly better than guessing](images/07_branch_roles.png)

| Three best-trained models, all sizes | Median center error | Names that can be read from it |
|---|---:|---:|
| Both branches | 0.20 to 0.28 px | |
| Deep branch alone | 0.29 to 0.99 px | 32% to 41% (guessing is 33%) |
| Shallow branch alone | 4 to 63 px | 99.3% to 100% |

**The deep branch finds the shape and the shallow one names it.**

**3. Show them different shapes.** Silencing is a little unfair, since the model never met a silent branch
in training. So we also kept both working, but showed the two branches different shapes in the same place.
Say the deep one sees a circle and the shallow one a triangle. What does the model answer?

| The name matches what... | Range over nine models and four sizes |
|---|---:|
| the shallow branch saw | 97.7% to 100% |
| the deep branch saw | 0% to 1.1% |

The answer is "triangle", and the point stays on the shape, with a median error of 0.8 px or less in
every case.

All three tests agree in **all nine** joined models we trained from scratch, across three kinds of training.
The other six are a little less clean than the three above: the deep branch alone is up to 1.5 px off, and
names can be read from it up to 44% of the time, against 92% to 100% for the shallow one. Nobody told the
models to split the work this way.

**Watch it happen** (under two minutes, using the model's real feature maps and answers):

![Animation: one image goes through a shallow and a deep network at the same time. Then the two are shown different shapes in the same place, and the joined model names the one the shallow network saw. Marks for 180 images show that the three shapes lie apart in the numbers of the shallow network and are mixed up in those of the deep one. With the shallow network silenced the point stays on the shape, with the deep one silenced it flies off. Nine models trained from scratch all split the work this way](images/07_joining_small_models.gif)

### Learning speed

| Epochs until... | One small | Two joined | One bigger |
|---|---:|---:|---:|
| error is under 2 px | 88 to 336 | 70 to 117 | 50 to 61 |
| 90% are named correctly | 200 to 374 | 125 to 149 | 159 to 271 |

(Averaged over 10 epochs, from the runs with 1,500 epochs and a shrinking learning rate.)

After 500 epochs the small model was nowhere near done: its three runs named 97%, 89% and only 41%
of the smallest shapes. The bigger model locates shapes first, but the joined one names them first. There is also a
moment where the two jobs get in each other's way: as the bigger model starts to learn names, its
position error goes *up* by 25% to 85% before it recovers, in all six runs we have. In the six
joined runs it rose by 9% at most. That fits the split above, since naming and locating mostly
use different branches, but we have not tested whether it is the cause.

### Does it matter how they are joined?

We also trained the branches separately first, in two ways: as **generalists** (both on all sizes) or as
**specialists** (the shallow one on shapes of 20-64 px, the deep one on 64-128 px). Then we either kept them
**frozen** and trained only the mixing layer, or **tuned** everything together (fine-tuning). These runs used 500
epochs per stage and a steady learning rate.

| | Solved | Smallest shapes named correctly | Median center error, all sizes |
|---|:---:|---:|---:|
| From scratch together, 1,500 epochs | 3 of 3 | 99.7% to 99.9% | 0.24 to 0.34 px |
| Two generalists, frozen | 3 of 3 | 99.1% to 99.6% | 0.63 to 1.37 px |
| Two specialists, tuned | 2 of 3 | 98.8% to 99.5% | 0.45 to 0.63 px |
| Two generalists, tuned | 1 of 3 | 97.0% to 99.8% | 0.41 to 0.74 px |
| Two specialists, frozen (one training) | 0 of 1 | 98.0% | 0.64 to 1.67 px |
| From scratch together, 500 epochs | 0 of 3 | 96.3% to 98.2% | 0.37 to 0.54 px |

Many of these sit within a point of the 99% line, and with a steady learning rate a run can
move that much from one epoch to the next ([report 5](05_training_settings.md)). So we would not
rank the methods. Two things do stand out:

- **Freezing worked for generalists, at a price.** Two finished ones can be combined by training a 390-parameter
  layer, but they stay 0.6 to 1.4 px off. The one pair of frozen specialists we trained did not solve the task.
- **Specialists are very good at their own sizes.** The shallow network named 99.8% of the smallest
  shapes when trained on small ones only, and 97.2% to 98.2% when trained on all sizes.

Branches that first learned by themselves do **not** split the task this cleanly afterwards. Shown two
different shapes, those models sometimes follow one branch and sometimes the other. The clean split only
appeared when the two learned together from the start.

## What this shows

- **Joining is a good use of parameters.** The joined model beats its own deep branch at every size
  and comes within 0.03 px of a single model 2.5 times larger.
- **What it saves is training.** The gap in reliability shows up when training is short or the
  learning rate is steady. With the best training it disappears.
- **Two different branches beat two identical ones.** After 500 epochs, two deep branches (92,982
  parameters) were less precise than one shallow and one deep (0.52-0.64 against 0.40-0.50 px).
- **Networks can organize themselves.** YOLOX, a detector from 2021, was *designed* with separate
  parts for "what" and "where", and its authors [measured a gain from it](https://arxiv.org/abs/2107.08430).
  Here the same split appeared without being asked for.

## What we got wrong on the way

An early look at these runs suggested that joining was the only reliable way to solve the task:
3 of 3 against 1 of 3 for the bigger model. That was true for a steady learning rate, but the
verdict depended on which epoch training happened to stop at. Shrinking the learning rate removed the
wobble, and with it most of the difference.

## How sure we are

- **The split of work:** very sure for this pair of branches, since all nine models show it in three
  different tests.
- **Why we read the names directly.** With the deep branch silenced, the finished model names anything from
  67% to 100% of shapes correctly at the true center, which looks as if the shallow branch were unsure. It
  is not. Silencing upsets the balance the mixing layer had learned between the names, so a model may then
  get one shape mostly wrong and the other two right, which comes to about 67%.
- **Coming close to a bigger model:** three seeds each with little spread. Below 64 px the two overlap. From 64 px
  on, the bigger model is ahead by 0.02 to 0.03 px, or 10% to 12%, and the trainings do not overlap.
- **Solving it in 500 epochs:** the joined runs are over the line by a little (99.0% to 99.4%) and the
  bigger ones under by a little (97.8% to 98.9%). They do not overlap, but it is a small gap.
  The gap to the small model is large.
- **No single model of exactly the same size was tested.** The joined model is much closer to the
  bigger single model than its size suggests, but part of its lead over the small one is simply size.
- One task, one shape per image. Whether the split survives several shapes is a question for report 4.

## Reproduce it

```bash
# The joined model, trained together from scratch
python -m scripts.run_training --task heatmap --branches 8x4,8x6 --gpu-data \
    --epochs 1500 --lr 1e-3 --lr-decay cosine --num-val-images 1000 --seed 1

# The single models: the same, with --width 8 --depth 6 or --width 16 --depth 6
# instead of --branches. For the short runs use --epochs 500; for a steady learning
# rate leave out --lr-decay.

# From trained branches (add --freeze-branches to train only the mixing layer)
python -m scripts.run_training --task heatmap --branch-runs runs/<shallow run>,runs/<deep run> \
    --gpu-data --epochs 500 --lr 1e-3 --num-val-images 1000 --seed 1

# Repeat with --seed 2 and 3, then:
python -m scripts.eval_by_size runs/<each run> --num-images 10000 --test-seed 20261228 \
    --out docs/reports/data/07_joined_models.json
python -m scripts.branch_roles runs/<each joined run> --test-seed 20261228 \
    --out docs/reports/data/07_branch_roles.json
python -m scripts.export_curves runs/<each 1,500-epoch run> --every 1 \
    --out docs/reports/data/07_learning_curves.json   # we kept the first 600 epochs
python -m scripts.make_report_figures
```
