# X post

Do not post this for me. Measured on Stonehold, seeds 1000–1023, after 40 training episodes. Stonehold is the real-time grid stand-in in this repo. It is not Minecraft and it is not a KradleBench score. KradleBench has no public API. No LLM was used: the planner is depth-limited search and the governor is LinUCB. The numbers below are 24-seed means. A single seed can differ (seed 1000 fixed-medium is 192.77; the 24-seed mean is 196.845).

## Thread

Post 1 (142 characters):

@kradleai found models lose in live worlds by thinking too long or too little. I built a think-time governor that picks fast vs slow per step.

Post 2 (152 characters):

Stonehold, 24 held-out seeds: governor 226.35 and shelter 24/24 in 60 ticks. Always-fast 60.6 and 0/24. Fixed medium 196.845. Always-slow 38.6 and 0/24.

Post 3 (172 characters):

One deeper search when lava blocks the greedy step, fast when a zombie is within 3 tiles. https://github.com/junaidAbdulhamid/think-time-governor @JamesTamplin @kelmoujahid

## Single post, if the thread is too much

268 characters:

@kradleai models lose live worlds by thinking too long or too little. My think-time governor scores 226.35 vs 60.6 fast, 196.845 fixed, 38.6 slow on Stonehold (24 seeds, shelter 24/24). https://github.com/junaidAbdulhamid/think-time-governor @JamesTamplin @kelmoujahid
