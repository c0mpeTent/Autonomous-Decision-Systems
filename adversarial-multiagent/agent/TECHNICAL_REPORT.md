Om Bavishi (2024CS50074), Om Meena (2024CS10111)

CORE IDEAS

Every cycle each player copies the world model into plain numbers and takes exactly one primary
action. Each decision is wrapped in try/except with a simple fallback, so an error never leaves
a player idle.

1. Reach model (the basis of every probability)
The ball path is simulated cycle by cycle with the server's decay. For every player we find the
first cycle he can control the ball on that path, counting the turns he needs, his dash
acceleration from his current speed, and his stamina. Opponents are modelled cautiously: no
turning cost, and any speed they already have towards the point counts for them. Their goalie
can catch inside his own box. An action works if our man gets there first; the margin in cycles
gives its success probability p, so our passes are never over-rated.

2. On-ball candidates (at most 10)
- up to 2 best shots, aimed across the goal mouth (up to 30 m out, with high-speed power blasts
  up to 3.0 m/cycle when space permits, and open-post detection if the keeper is displaced);
- passes to each teammate, to his feet or led 3.5 or 7 m along his run (three angles): the best
  to-feet and best lead pass per teammate, plus an escape pass when trapped and edge-of-box
  cutbacks into the central pocket when attacking wide;
- self-passes, knocking the ball 3.5-16 m into space and running onto it;
- the two best dribbles;
- hold, only when nobody can arrive within 2 cycles;
- long balls into space, in our half;
- clear, in our third with a man on us, and in our own box once opponents are closing in.
Receivers who are offside at the kick get no pass. The offside line is the second-last
opponent, never behind the ball or halfway.
Back-pass guard: our keeper catching a teammate's pass gives them an indirect free kick in our
box. So no pass back into our box towards goal is offered if it would be collected 3+ m back
(lead pass) or near the goal line, since a missed one rolls to the keeper.

3. Evaluation: expected utility, u = p * vs + (1 - p) * vt
- vs (our ball where it arrives): possession value of the spot plus a passing-options term,
  mixed with the value of losing it there, weighted by how soon the first opponent can contest it.
- vt (their ball where they win it): minus their possession value, plus our defensive-shape
  value and part of the rest-defence penalty.
- Shot: worth 1 if it scores; otherwise their ball at the goal line plus part of the rebound bonus.
- Hold: costs more for every consecutive cycle held, so the carrier does not stall.

4. Search: expectimax with star pruning and iterative deepening
- After a success we project the next state: the receiver has the ball, the nearest opponent has
  closed in, and everyone else has drifted on their momentum. The new holder's best follow-up
  (shot or onward pass) is then searched: a chance node (p / 1-p) under a max node.
- Iterative deepening to depth 4 within a time cap of about 60 ms, scaled down if the match
  budget gets tight. Depth 2 always counts; deeper levels only if fully finished.
- Star pruning: skip an action if even a certain goal on success could not beat the best value
  so far. Candidates are searched best first, ordered by a cheap estimate.
- Choice: highest u. Near-ties (within 0.02) go to the more purposeful kind (shot > forward pass
  > forward dribble > hold > back pass > clear). Inside 24 m a viable shot with p >= 0.35 wins
  unless clearly worse. Multi-touch kicks continue up to 3 cycles unless their p collapses.

5. Off-ball: loose ball
Every player is raced to the ball path. If we are first, the fastest man intercepts and the
others support around the collection point. If an opponent is first by 3+ cycles, we defend his
receiving point instead of chasing. In a close race the chaser goes and the rest keep the shape.

6. Off-ball: defence
- Presser: whoever reaches the carrier's likely path first. The previous presser keeps the job
  unless someone is 2 cycles quicker.
- Contain first, tackle late: he cuts the carrier off from a point 2 m goal-side of his run,
  engages when close, and tackles when the tackle probability is at least 0.75. A deliberate foul
  tackle is allowed only within 32 m of our goal, outside our box, and once per player.
- Slots for the others:
  - a blocker on the ball-goal line, dropped only when the ball is wide in their half;
  - markers on their receivers nearest our goal. An opponent model counts who actually receives
    their passes, and those men are marked first. Only men at most 6 m upfield of the ball are
    marked (or anyone within 35 m of our goal), which covers runners level with the ball, as at
    kickoffs. When marking an opponent past the ball (o.x < bx - 2 m), the marker stands
    goal-side of his run rather than in the passing lane, preventing counter breakaways;
  - zone spots for spare men, halfway to our goal but at most 12 m behind the ball.
  When the presser is beaten, the blocker meets the carrier's run 6 cycles ahead.
- Players are assigned to slots by the least total distance over all permutations. Roles are
  sticky (2.5 m bias) and ties break by uniform number, so all teammates agree without talking.

7. Off-ball: support in attack
Anchors move with the ball:
- pivot, 7 m behind it, as a safety outlet;
- width, on the far flank (inside and behind it when the ball is on a touchline);
- pocket, in the half-space or just past their pressing line, becoming a box runner in their
  third;
- rest defender, goal-side of any striker left within 2.5 m behind the ball (standing 4 m goal-side).
All anchors stay 2.5 m onside. Each player scores the anchor and 8 points 4 m around it by their
value as a pass target, with small costs for running and for crowding the ball, and moves to
the best one.

8. Stamina
Dash power is graded: drift, normal run, sprint to press or cover, and a sprint for recovery
runs. Recovery sprints stop at stamina 2600, staying clear of 2400, where recovery drops for good.
