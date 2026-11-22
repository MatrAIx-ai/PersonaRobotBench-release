# Retained failed drop control

This is a real failed furnished-room episode from before the drop-clearance waypoint was added. It is not accepted delivery evidence. The original controller source is preserved as `native_policy_before_fix.py`, whose hash matches this report.

The bottle was natively grasped, lifted, transported and intentionally released before delivery. It dropped as expected (persona success false, independent progress 0.8), but hit the left ankle at 27.4 s with approximately 0.4514 Ns impulse, then also contacted the right ankle. `no_unexpected_robot_contacts` is false. The strict suite stopped at this failure; no geometry audit or accepted status was fabricated.

The correction adds a move over open floor outside both feet before opening the fingers. Contact thresholds, bottle/robot colliders, gravity and success/progress scoring are unchanged. Fresh final episodes are stored separately under `home_*`.

To verify these historical bytes and the original score without asserting equality to current code:

```bash
python tasks/beverage_selection/verify_delivery.py tasks/beverage_selection/records/failed_drop_before_clearance --archived-sources
```

Archive consistency is distinct from physical acceptance: this report retains its failed integrity check.
