# How A* playability is calculated

## Prepare the level

Decode each `*_generated.npy` using its saved channel codebook. Each of the 16 × 176 cells has one terrain or object tile. The independent path channel is unused.

Add eight columns before and eight columns after the generated map. Both pads contain air above two rows of solid ground. Place `M` at row 13, column 0 and `F` at row 13, column 191, using zero-based coordinates measured from the top left of the padded map. Mario starts over the same ground for every sample, and the finish is beyond the generated content. Every tile in the 176 generated columns stays in its original order.

## Run the agent

The evaluator runs `agents.robinBaumgarten.Agent` from the bundled Mario-Fun-Study JAR. This is the agent the study's wrapper calls `Runner`. The Java entry point starts one continuous, headless game per sample with small Mario and a 60-second in-game clock. The bundled engine gives the agent a nominal 40 ms per decision. Those are separate timers, and the shorter timer governs individual planning decisions while the in-game clock limits the attempt. Available compute can affect the agent's decisions.

## Score the result

Playability is the number of samples from the input epoch that end in `WIN` divided by all generated samples evaluated from that epoch. `LOSE` and `TIME_OUT` remain in the denominator. The terminal reports the percentage, which is 100 times that fraction. For example, four wins out of five samples give 80% playability. The JSON reports the epoch name in `epoch`, the fraction in `overall.playability`, and the percentage in `overall.playability_percent`.

The CSV records the engine's own completion ratio, which includes the padded area. It also records the maximum horizontal position reached by Mario and the fraction of the generated width that position covers. To calculate that fraction, convert pixels to columns by dividing by 16, subtract the eight starting columns, and divide by 176. Clip the result to the interval from 0 to 1. Reaching the right edge of the generated area can give full generated-section progress before the engine declares a win at the flag.

A clear shows that this agent executed a successful route under these settings. A loss or timeout describes that individual attempt.

## References

- Togelius, Karakovskiy, and Baumgarten (2010). *The 2009 Mario AI Competition* describes the competition and Baumgarten's A* controller. [IEEE paper](https://doi.org/10.1109/CEC.2010.5586133)
- Sudhakaran et al. (2023). *MarioGPT* uses Baumgarten's A* agent to test the playability of generated levels and discusses sensitivity to available compute. The evaluator here uses one attempt for each sample. [NeurIPS paper, §4.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/a9bbeb2858dfbdbd4c19814e5d80ec60-Paper-Conference.pdf#page=6)
- Wang et al. (2025). *Fun as Moderate Divergence* describes the Mario-Fun-Study experiments. The accompanying release supplies the `Runner` used here. [IEEE paper](https://doi.org/10.1109/TG.2024.3456101) · [Study's agent wrapper](../../datasets/fun-study-dataset-analysis/Mario-Fun-Study/src/smb/proxy.py)
