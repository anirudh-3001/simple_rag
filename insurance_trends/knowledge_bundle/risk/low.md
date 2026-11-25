---
type: Risk Level
title: "Low compliance risk"
description: "Customer complaints (claim rejections, delays, premium hikes, poor service) and ongoing natural disasters."
level: LOW
priority: 3
terms: ["claim rejected", "claim denied", "cashless denied", "settlement delay", "claim pending", "claim stuck", "premium hike", "premium doubled", "premium jumped", "poor service", "no response", "deductions", "flood", "floods", "cyclone", "landslide", "earthquake", "natural disaster"]
reason_prefix: "Customer complaint or disaster sensitivity detected"
action: "Sensitivity review before referencing in marketing."
tags: ["compliance", "risk"]
generated: { by: claude/opus-5.5, at: 2026-11-17T00:00:00Z }
status: stable
---

# Definition

Customer complaints (claim rejections, delays, premium hikes, poor service) and ongoing natural disasters. A cluster gets this level when its posts contain any of the `terms`; levels are checked in `priority` order, so HIGH wins over MEDIUM and LOW.

# Required action

- Run a sensitivity review before referencing the trend.
- Prefer helpful, service-led messaging over promotion.

# Related

- [Claims Experience category](/categories/claims-experience.md)
- [Premium & Pricing category](/categories/premium-pricing.md)
- [Catastrophe & Climate Risk category](/categories/catastrophe.md)
