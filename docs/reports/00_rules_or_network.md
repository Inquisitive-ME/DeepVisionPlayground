# 0. When do you need a neural network at all?

**Short answer: not to locate these shapes.** On plain images a few lines of OpenCV beat every network we have scored.
In heavy noise a network won at first. Then we repaired the rules, and gave the network more training. Now about 20
lines locate shapes better than our networks in nearly every case, faint ones included, and 20 more name them just as
well. A network is better at placing shapes that are partly hidden. And nobody had to work out its rules.

*Corrected on December 25, 2026. The first version said that a network is a little better at names. That was only true
for the way our rule compared the shapes, see "Names" below.*

![Average miss and share named correctly in heavy noise, for four shape sizes and five color differences. The first rule is good on strong colors, and far worse than the rest on small faint shapes. The better rule has the lowest miss nearly everywhere. The better rule and the two networks with more training are about level at names](images/00_faint_shapes.png)

## The question

This project studies how networks learn to see, so the first thing to ask is where a network is worth it. A rule
written by hand needs no training, and when it fails you can find out why.

The task: a 256 px image shows a rectangle, a circle or a triangle, 20 to 128 px in size, in any color on a plain
background. Where is its center, and which shape is it? We generate the images, so we know the answers.

## What was run

**Rules.** Each marks the pixels of the shape and answers with their centroid, the average position. The name comes
from how much of its minimum area rectangle, the tightest box around it, the shape fills: a triangle half, a circle
79%, a rectangle all of it. Only "sum over areas" fits a rectangle, an ellipse and a triangle around the shape, and
takes the one with the largest IoU, the share of pixels they have in common.

- **Same color:** the most common color along the border is background. Everything else is the shape. This is simple
  background subtraction.
- **Blur and split** (the first rule in the graph): a Gaussian blur, then Otsu's method, which splits the pixels into
  two groups by their distance from the background color. Keep the largest connected component.
- **Sum over areas** (the better rule): blob detection at six scales. Blur the image six times, from a little to a
  lot. Take the point that stands out most, allowing for the noise each blur leaves. Cut the shape out around it,
  halfway between its color and the background.
- **Peeling,** for several shapes: cut out the largest connected component of the most common color that is left, and
  repeat.

**The network** has 184,086 parameters and draws a small map that is bright where a center is. Unless we say
otherwise, it was trained on the kind of images it is tested on, for 1,500 epochs of 1,000 new images, three times
from different seeds. We also trained the averaging network of [report 1](01_coordinates_vs_heatmap.md), the most precise
one on clean images. In this noise it did worse than the map in nearly every case, and the graph leaves it out.

Heavy noise means a standard deviation of 50 levels out of 255. Here it is on shapes of 30 to 40 px. The numbers are
the distance between the shape's color and the background's:

![Five noisy images with a small shape marked in each. At a color difference of 120 or more it is obvious, at 15 to 30 barely visible, at 8 to 15 almost impossible to see](images/00_faint_examples.png)

## Results

**Plain images: the simplest rule wins.** "Same color" misses by 0.01 to 0.02 px on average and names every shape
correctly. Our most precise network, from [report 1](01_coordinates_vs_heatmap.md), misses by 0.06 to 0.17 px (three
trainings). But the rule is brittle: with light noise it is 57 to 87 px off.

**Faint shapes in noise: the better rule locates them best.** The first rule lost badly here, so we repaired it. Then
the network got a second try too: once with four times more training, and once twice as wide (733,734 parameters) with
three times more. For shapes of 20 to 40 px with a color difference of 15 to 30:

| | Average miss | Named correctly |
|---|---:|---:|
| First rule | 45 px | 41% |
| Better rule | 3.0 px | 66% |
| Network, first try (three trainings) | 4.9 px | 58% |
| Network, four times more training (one training) | 3.6 px | 68% |
| Bigger network, three times more training (one training) | 3.3 px | 69% |

The two rows for the rules join two settings, one chosen for the position and one for the names. With one setting for
everything, the better rule is 2.9 px off and names 63%, the first one 54 px and 35%.

Over all 20 combinations of size and color, the better rule misses by less than both of the new networks in 18. In the
faintest colors they are ahead on the smallest shapes, with 30 to 31 px against 35, and about level on the next size.

**Names: about level, once the rule compares whole shapes.** Our limits for "half", "79%" and "all" assumed clean
outlines, and noise makes them ragged. First we filled in dents and set new limits. But both new networks were ahead in 9
of the 20 combinations, by 11 to 15 points on the smallest shapes in stronger colors: limits that fit one kind of edge
do not fit another. So now the rule has no limits. It takes the rectangle, ellipse or triangle that fits best, and names 95
to 100% of the smallest shapes when the difference is above 30. The two networks get 93 to 99%. Of all 20 combinations,
the rule is ahead of both by more than a point in 4, and behind both in 1: the smallest shapes at 15 to 30, in the
table above. The rest is closer than that.

**Is there anything there at all?** Every finder gets a cutoff that lets 1 in 100 empty noisy images fool it. This is
how many shapes of 20 to 40 px it still finds, to within 16 px:

| Color difference | First rule, best of three blurs | Better rule | Network, first try (three trainings) |
|---|---:|---:|---:|
| 30-60 | 87% | 100% | 100% |
| 15-30 | 46% | 94% | 93 to 94% |
| 8-15 | 7% | 46% | 48 to 49% |

**Several shapes: about level.** Here shapes are 20 to 90 px, at least 50 levels from the background, and peeling is
told how strong the noise is. Images with every shape found and named, and nothing extra:

| | Peeling, first version | Peeling, repaired | Network, first try |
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
| Faint objects in noise: where are they? | Rules that add up evidence over an area |
| Faint objects in noise: what are they? | Either: rules that compare whole shapes, or a network with long training |
| Objects that hide parts of each other | A network, if position matters most |
| Photos: a cat, a face | A network. Nobody can write that rule down |

The last row is not a result of ours. Our images follow rules that we wrote, so they favor rules, and they cannot
show the case networks are really for.

## What this shows

- **When one side loses, look at how it was built first.** On small faint shapes, repairs took the rule from 45 px to
  3.0, and more training took the network from 58% of the names to 68%. After either first try, we would have given
  the wrong answer. After the second one we did: the first version of this report had the network ahead at names.
- **What a network saves you is working out the rule.** Every repair of a rule took somebody who looked at the
  failures and knew what to change. The network needed more examples and more time.

## How sure we are

- **Both sides had a second try on faint shapes, after we had seen the first scores.** We repaired the rules, knowing
  which noise was coming, and then trained the two new networks, one training each. The names of the rule had a third
  try, the networks did not. The networks for empty images and several shapes had no second try. More training might help
  there too.
- **The rules got their best blur for each color difference,** one for position and one for names, chosen on other
  images. A network has one set of weights for everything. With one blur for everything, the better rule still misses
  by less than both new networks in 17 of 20 combinations. On names it is then behind by more than a point in 4, and
  ahead in 4.
- **The networks trained on color differences of 8 to 60.** Stronger ones, left of the gray area in the graph, were
  new to it.
- **Three trainings** stand behind every other network number in noise, and they agree closely. On clean images with
  several shapes it is one, with an older recipe (1,000 epochs, steady learning rate).
- **In the last two results tables, differences of 1 to 3 points are too small to count.** They rest on 1,000 to 1,500
  images per number, the graph on 2,000. Partly hidden shapes are 60 to 210 per test.
- **Better rules may well exist.** We stopped when these were good enough to answer the question.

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
# The second tries: epochs: 6000, and width: 32 with epochs: 4500. On a CPU, the scoring below draws the same images
# for rules and networks.

python -m scripts.rules_or_network faint --out faint_rules.json
CUDA_VISIBLE_DEVICES="" python -m scripts.eval_by_size runs/<each run> --num-images 2000 \
    --test-seed 20270122 --out faint_15.json \
    --test-images '{"color_threshold": 15, "max_color_distance": 30, "add_noise": true, "noise_std": 50}'  # and so on
python -m scripts.rules_or_network empty smooth_and_split:{2,3,6} sum_over_areas runs/<each run> \
    --num-images 1000 --out docs/reports/data/00_empty.json
python -m scripts.rules_or_network several peel_colors runs/<each run> --noise 25 --num-images 1500 \
    --test-seed 20270202 --out several_noise.json    # and without --noise
python -m scripts.make_report_figures
```

The numbers are in [`data/00_faint.json`](data/00_faint.json) (with medians, and the
averaging network), [`data/00_empty.json`](data/00_empty.json) and [`data/00_several.json`](data/00_several.json).
Those for plain images are in [`data/01_hand_written.json`](data/01_hand_written.json) and
[`data/01_three_ways.json`](data/01_three_ways.json). The rules are in
[`scripts/classical_finder.py`](../../scripts/classical_finder.py).