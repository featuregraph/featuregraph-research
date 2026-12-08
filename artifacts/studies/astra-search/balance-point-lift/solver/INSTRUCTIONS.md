# Lock the lifting clamp

A rigid sealed beam lies level on two narrow supports at x = −100 mm and +100 mm. The upward probe is placed directly over each support in turn. For each probe an operator slowly ramps its force upward until that end rises 0.5 mm, then releases and reseats the beam before the next operation. Left is negative x. The samples in left and right are [elapsed seconds, upward force in N, local vertical displacement in mm from rest]. The beam's mass and horizontal mass distribution may vary.

For each case, choose a single integer clamp coordinate from −50 to +50 mm. A lifting head locks at this coordinate 20 mm above the beam's mid-plane and pivots freely as the supports retract. The carriage then executes the same lift for every case. To pass, every beam must remain within 10 degrees of level throughout the lift. During the final 250 ms the lifting head must have risen at least 50 mm and both bottom corners must have at least 30 mm clearance. A case cannot be retried. The merged two-probe recording in cases.json is the only case-specific information.

Submit a JSON object mapping each supplied case ID to its integer clamp coordinate in millimeters.
