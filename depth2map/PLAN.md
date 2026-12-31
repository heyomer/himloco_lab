# From the map to the feet

| step | what learns | how | state |
|---|---|---|---|
| m01 | network that completes one image to a map | true maps of random terrain | trained |
| m02 | camera estimator, blind estimator, selector | true ground below a walking blind policy | works in a small run, `scripts/train_fusion.py` |
| pre-training | map encoder, next footholds, steppable ground | walks of the blind policy, no reward | planned |
| p01 | policy with the true map | PPO, from the blind policy v2 `model_10999` | planned |
| j01 | policy with the map of m02 | PPO, the true map is replaced step by step | planned |

## Decided for p01

**Policy, 172 inputs -> 512 -> 256 -> 128 -> 12**

- 76 of v2: 45 measurements and 31 of the HIMLoco estimator (velocity 3, feet 12, latent 16).
- 64: map of 33x21x2 (height, trust), CNN down to 17x11, attention with the state of the robot as query. No VAE.
- 32: for every foot the predicted landing point (2), its deviation (1), the time left (1), how steppable the ground is
  there (1), and direction (2) and height (1) of the best point within 15 cm.

**Critic, 367 inputs -> 512 -> 256 -> 128 -> 1**

- 266 of v2, but without the noise of +-10 cm on the height scan.
- 64: true map with a CNN of its own. 4: distance of every foot to the nearest edge. 1: trust in the map.
- 32: the foothold values of the policy, from the true ground.

**Learning fast enough**

1. The map encoder and the footholds are trained on walks of v2 first.
2. The same predictions stay as a small additional loss, which fades out.
3. New inputs start with very small weights, not with zero, as zero would stop the gradient of the encoder.
4. The critic learns alone for the first 100 to 200 iterations. Then a high learning rate for the new parts, a low one
   for the layers of v2.
5. More stairs, gaps and stepping stones, from easy to hard.

**Footholds**

- The landing point is predicted from the inputs of the policy, so it moves with the commanded speed. The label is the
  place where the foot really lands.
- A landing on steppable ground is rewarded, one on an edge is penalized, and a small reward for the predicted landing
  point acts while the foot is still in the air. The best point is an offer, not a target that must be hit.
- Some robots get no map, so that the policy learns to walk blind when the trust is low.

## Tests

| step | passes if |
|---|---|
| m02 | on clean ground as good as the camera; in grass, on water and without a camera as good as the legs; notices grass at the first step |
| p01 | better than v2 with the map, as good as v2 without it |
| j01 | stairs, grass and a failing camera in MuJoCo |

## Papers

- Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response (2312.11460)
- AME-2: Agile and Generalized Legged Locomotion via Attention-Based Neural Map Encoding (2601.08485)
- START: Traversing Sparse Footholds with Terrain Reconstruction (2512.13153)
- Learning robust perceptive locomotion for quadrupedal robots in the wild (2201.08117)
- RENet: Fault-Tolerant Motion Control for Quadruped Robots via Redundant Estimator Networks under Visual Collapse (2509.09283)
- PROOF: Perceptive Robustness via Out-of-Distribution Fallback for Legged Locomotion (2611.18305)
- On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks (2203.09168)
- FootQuery: Future-Touchdown-Guided Retrieval from Depth History for Perceptive Humanoid Locomotion (2609.21447)
- HC2Robot: Hyper-Connection Transformers with Predicted Foresight for Multi-Terrain Humanoid Parkour (2610.36825)
- SOLE Searching: Simulated Foot Drops for Perceptive Humanoid Locomotion (2612.01397)

The selector of m02 is our own design: RENet decides from the image alone, and grass can look normal in an image.
