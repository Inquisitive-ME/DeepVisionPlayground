# 0. When do you need a neural network at all?

**Short answer: not to find these shapes.** On plain images a few lines of OpenCV beat every network we have scored.
In heavy noise a network won at first. Then we looked at why the rules lost, and repaired them. Now about 20 lines
find faint shapes better than the network, and name the faintest ones better too. The network is still better at
placing shapes that are partly hidden. And nobody had to work out its rules.

![Average miss and share named correctly in heavy noise, for four shape sizes and five color differences. The first rule matches the network or beats it on strong colors, and is far worse on small faint shapes. The better rule has the lowest miss nearly everywhere, and names the faintest shapes best](images/00_faint_shapes.png)

## The question

This project studies how networks learn to see, so the first thing to ask is where a network is worth it. A rule
written by hand needs no training, and when it fails you can find out why.

The task: a 256 px image shows a rectangle, a circle or a triangle, 20 to 128 px in size, in any color on a plain
background. Where is its center, and which shape is it? We generate the images, so we know the answers.

## What was run

**Rules.** Each marks the pixels of the shape and answers with their average position. The name comes from how
much of its tightest box the shape fills: a triangle half, a circle 79%, a rectangle all of it.

- **Same color:** the most common color along the border is background. Everything else is the shape.
- **Blur and split** (the first rule in the graph): blur, split the pixels into two groups by their distance from the
  background color, keep the largest piece.
- **Sum over areas** (the better rule): blur the image six times, from a little to a lot. Take the point that stands
  out most, allowing for the noise each blur leaves. Cut the shape out around it, halfway between its color and the
  background.
- **Peeling,** for several shapes: cut out the largest piece of the most common color that is left, and repeat.

**The network** has 184,086 parameters and draws a small map that is bright where a center is. Unless we say
otherwise, it was trained on the kind of images it is tested on, for 1,500 epochs of 1,000 new images, three times
from different seeds.

Heavy noise means a standard deviation of 50 levels out of 255. Here it is on shapes of 30 to 40 px. The numbers are
the distance between the shape's color and the background's:

![Five noisy images with a small shape marked in each. At a color difference of 120 or more it is obvious, at 15 to 30 barely visible, at 8 to 15 almost impossible to see](images/00_faint_examples.png)

## Results

**Plain images: the simplest rule wins.** "Same color" misses by 0.01 to 0.02 px on average and names every shape
correctly. Our most precise network, from [report 1](01_coordinates_vs_heatmap.md), misses by 0.06 to 0.17 px (three
trainings). But the rule is brittle: with light noise it is 57 to 87 px off.

**Faint shapes in noise: the first rule loses, the better one wins.** For shapes of 20 to 40 px with a color
difference of 15 to 30, the average miss is 45 px for the first rule, 4.8 px for the network and 3.0 px for the better
rule. Over all 20 combinations of size and color, the better rule is ahead of all three trainings in 18, and level in
two.

Names needed their own repair. Our limits for "half", "79%" and "all" assumed clean outlines, and noise makes them
ragged. With dents filled in and new limits, the better rule beats the network at every size when the difference is
below 30. From 30 to 60 it is ahead only on the smallest shapes. On strong colors the new limits do harm: at 120 or
more, 84% of the smallest are named correctly, where the first rule gets 98%.

**Is there anything there at all?** Every finder gets a cutoff that lets 1 in 100 empty noisy images fool it. This is
how many shapes of 20 to 40 px it still finds, to within 16 px:

| Color difference | First rule, best of three blurs | Better rule | Network, three trainings |
|---|---:|---:|---:|
| 30-60 | 87% | 100% | 100% |
| 15-30 | 46% | 94% | 93 to 94% |
| 8-15 | 7% | 46% | 48 to 49% |

**Several shapes: about level.** Here shapes are 20 to 90 px, at least 50 levels from the background, and peeling is
told how strong the noise is. Images with every shape found and named, and nothing extra:

| | Peeling, first version | Peeling, repaired | Network |
|---|---:|---:|---:|
| Clean, 0 to 3 shapes | 98% | 98% | 97% (one training) |
| Clean, 2 or 3 that may overlap | 92% | 93% | 90% (one training) |
| Noise of 25 levels, 0 to 3 shapes | 90% | 97% | 98% |
| Noise of 25 levels, 2 or 3 that may overlap | 77% | 90% | 90 to 92% |

The repair: less blur, and no scraps under 120 pixels.

**Partly hidden shapes: the network places them better.** It misses their centers by 6 to 7 px on average, peeling by
9 to 12. A perfect cut-out of the visible part would be 9 to 10 px off, so the network has learned to allow for what
it cannot see. But where shapes overlap it overlooks 11 to 14% of the hidden ones, and peeling 0 to 2%. We have not
tried to write a rule that completes a hidden shape.

## When to use which

| Your images | Start with |
|---|---|
| You can say what sets the object apart, and it stays true | Rules |
| Faint objects in noise of a known kind | Rules that add up evidence over an area |
| Objects that hide parts of each other | A network, if position matters most |
| Photos: a cat, a face | A network. Nobody can write that rule down |

The last row is not a result of ours. Our images follow rules that we wrote, so they favor rules, and they cannot
show the case networks are really for.

## What this shows

- **When a rule loses, check the rule first.** The network was ahead three times: on small faint shapes, on their
  names, and on several shapes in noise. Each time most of its lead came from a poor choice of ours.
- **What a network saves you is working out the rule.** Every repair took somebody who looked at the failures and knew
  what to change. The network got about as far from examples alone, with the same recipe each time.

## How sure we are

- **The rules had more care than the network.** We repaired them after seeing them lose, and knew which noise was
  coming. We had also seen some of the test scores before the last repairs. Nobody tuned the network for these tests.
  A larger one, or longer training, might take the lead back.
- **The rules got their best blur for each color difference,** one for position and one for names, chosen on other
  images than those in the results. In practice you may not know how faint your shapes are.
- **The network trained on color differences of 8 to 60.** Stronger ones, left of the gray area in the graph, were new
  to it.
- **Three trainings** stand behind every network number in noise, and they agree closely. On clean images with several
  shapes it is one training, with an older recipe (1,000 epochs, steady learning rate).
- **Differences of 1 to 3 points in the tables are too small to count.** They rest on 1,000 to 1,500 images each.
  Partly hidden shapes are 60 to 210 per test.
- **Better rules may well exist.** We stopped when these were good enough to answer the question.
- In the graph, rules and network saw the same shapes with different random noise, 2,000 images per point.

## Reproduce it

```bash
# One faint shape. For the empty images: task: multi_heatmap, and under train num_shapes_range: [0, 1],
# rotate_shapes: true, shape_size_range: [20, 128]. For several shapes: multi_heatmap, [0, 3], noise_std: 25,
# and no color limits.
cat > faint.yaml <<END
{task: heatmap, width: 16, depth: 6, gpu_data: true, epochs: 1500, lr: 0.001, lr_decay: cosine, seed: 1,
 train: {add_noise: true, noise_std: 50, color_threshold: 8, max_color_distance: 60}}
END
python -m scripts.run_training --config faint.yaml    # and with seed 2 and 3

python -m scripts.rules_or_network faint --out faint_rules.json
python -m scripts.eval_by_size runs/<each run> --num-images 2000 --test-seed 20270122 --out faint_15.json \
    --test-images '{"color_threshold": 15, "max_color_distance": 30, "add_noise": true, "noise_std": 50}'  # and so on
python -m scripts.rules_or_network empty smooth_and_split:{2,3,6} sum_over_areas runs/<each run> \
    --num-images 1000 --out docs/reports/data/00_empty.json
python -m scripts.rules_or_network several peel_colors runs/<each run> --noise 25 --num-images 1500 \
    --test-seed 20270202 --out several_noise.json    # and without --noise
python -m scripts.make_report_figures
```

The numbers are in [`data/00_faint.json`](data/00_faint.json) (with medians, and a second kind of network that mostly
did worse), [`data/00_empty.json`](data/00_empty.json) and [`data/00_several.json`](data/00_several.json). Those for
plain images are in [`data/01_hand_written.json`](data/01_hand_written.json) and
[`data/01_three_ways.json`](data/01_three_ways.json). The rules are in
[`scripts/classical_finder.py`](../../scripts/classical_finder.py).