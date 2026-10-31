# First-guess doctrine (v1, adopted as direction by the forecaster 2026-10-30)

The first guess has two layers. **Layer 1** is the model probability of rainfall exceeding FFG within 25 mi (the ERO
definition), held to pre-registered tests that must show an improvement (VALIDATION.md). **Layer 2** is this doctrine:
forecaster-owned rules that turn Layer 1 into categories. A doctrine rule is accepted when it does no clear harm
(non-inferiority, below), is labeled on the map wherever it fires, and is reviewed case by case.

| Rule | Status |
|---|---|
| **D1** Thresholds 5 / 15 / 40 / 70% | Unchanged |
| **D2b** Low instability (GEFS CAPE < 50 J/kg and low rates, as the current cap) limits a cell to **Slight (39%)** instead of setting it to 14% | Candidate (VALIDATION.md section 71) |
| **D3(a)** Wet ground (30-day Stage IV >= 2x normal and >= 1 in) exempts a cell from D2 | Experimental (section 70: free on 16 months, unproven in the long history; section 71) |
| **D3(b)** Recent flooding nearby (back-to-back events) exempts from D2 | To develop, with spatial and event-continuity safeguards |
| **D3(c)** Extreme accumulation (24-h QPF >= 2 in or a >= 10-yr ARI signal) exempts from D2 | Priority: next test |
| **D3(d)** Burn scars | When burn-scar data are available |
| **Urban / terrain** | Separate, physically motivated rules (to develop) |
| **D4** Model B HIGH gate and small-area rule | Unchanged |
| **D5** Map labels: every cell a doctrine rule changes is marked with the reason; the pre-cap probability is always shown | Live on the interactive map (capped cells + pre-cap layer) |

**Principle.** A rule can be meteorologically defensible without being statistically validated, but it cannot be
presented as statistically validated merely because the available sample failed to demonstrate harm. Doctrine rules
accepted on non-inferiority are labeled "doctrine (not validated)" in VALIDATION.md, on the map and in any write-up;
only Layer 1 changes that pass a pre-registered improvement test are called validated.

**Verification.** Primary truth stays flash-flood impacts (Flash Flood Warnings + flash flood reports). Every doctrine
check also reports a sensitivity truth that adds areal Flood Warnings (FA.W), plus v2w and official UFVS.

**Acceptance (non-inferiority, pre-declared).** On the 16-month set: impact fair BSS not worse by > 0.001 overall and
by > 0.002 in the cool season (Oct-May) and the WEST cool season ("worse" = beyond the margin with P(worse) >= 80%),
plus the standing guardrails (event CSI, 40% POD, Day-1 systems, WEST Jun-Sep POD; Days 4-5 G1 / G2 / G5 / held-back).
Live: every day a rule fires goes on a case list with what verified; review after 10 firing days or at 2027-06-01.
