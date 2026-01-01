# SARSA: On-Policy Temporal Difference Learning  
**Cliff Walking Environment Implementation**

## Addis Ababa University  
**College of Natural and Computational Sciences**  
**Department of Computer Science**  
**Course:** Introduction to Artificial Intelligence  

### Group Members
- Rabuma Milisha – UGR/7371/14  
- Robsan Chimdi – UGR/4515/15  
- Robera Shimelis – UGR/1994/12  
- Merera Edosa – UGR/9521/15  

**Submission Date:** January 1, 2025  


## 1. Overview
This project implements the **SARSA (State–Action–Reward–State–Action)** algorithm from scratch using Python and NumPy. SARSA is an **on-policy Temporal Difference reinforcement learning algorithm** that updates its action-value estimates using the action actually taken by the current policy.

The algorithm is evaluated using the **Cliff Walking Grid World**, a classical reinforcement learning benchmark that highlights SARSA’s conservative and risk-aware behavior.


## 2. Mathematical Foundation

The SARSA update rule is:

Q(s, a) ← Q(s, a) + α [ r + γ Q(s′, a′) − Q(s, a) ]

Where:
- α is the learning rate  
- γ is the discount factor  
- r is the immediate reward  
- (s, a) is the current state-action pair  
- (s′, a′) is the next state-action pair chosen by the policy  

Because SARSA updates using the **next action selected by the same policy**, it is classified as an **on-policy** algorithm.

---

## 3. Environment Description

- Grid Size: 4 × 12  
- Start State: Bottom-left corner  
- Goal State: Bottom-right corner  
- Cliff Region: Bottom row (excluding start & goal)  

### Reward Structure
| Event | Reward |
|------|-------|
| Normal step | -1 |
| Falling into cliff | -100 |
| Reaching goal | +10 |

---

## 4. Implementation Choices

- Programming Language: Python  
- Libraries Used: NumPy, Matplotlib  
- State Representation: Tabular (48 states × 4 actions)  
- Policy: ε-greedy with exponential decay  
- Initialization: Small random Q-values  
- Episode Limit: 1000 steps per episode  

High-level machine learning libraries were intentionally avoided to comply with course requirements.

---

## 5. Experimental Setup

- Training Episodes: 5000  
- Metrics:
  - Cumulative reward per episode
  - Learning stability
  - Risk avoidance behavior  

Results are visualized using a learning curve plot.

---

## 6. Results and Discussion

The SARSA agent learns a **safe but longer path** to the goal, avoiding the cliff region. This behavior reflects SARSA’s on-policy nature, as it accounts for exploratory actions during learning. Unlike Q-learning, SARSA does not aggressively approach the cliff edge.

---

## 7. Limitations

- Sensitive to hyperparameter tuning  
- Slower convergence compared to off-policy methods  
- Tabular representation does not scale to large state spaces  
- Conservative policy may be suboptimal in some environments  

---

## 8. Conclusion

This implementation demonstrates that SARSA is a stable and effective on-policy reinforcement learning algorithm. Its conservative behavior makes it suitable for safety-critical applications. The project provides a solid foundation for understanding more advanced reinforcement learning methods.

---

## 9. How to Run

```bash
python sarsa_cliff_walking.py
