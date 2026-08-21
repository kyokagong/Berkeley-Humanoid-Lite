# Berkeley Humanoid Lite Power and CAN HTML Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build an offline interactive Chinese wiring guide for the current 12-motor lower body and its future battery/arm expansion.

**Architecture:** Use one dependency-free HTML page, one CommonJS/browser-compatible JavaScript file, and a local media directory. Keep safety prose and SVG diagrams in HTML; keep only power-limit calculation and DOM interaction in JavaScript.

**Tech Stack:** HTML5, CSS, inline SVG, vanilla JavaScript, Node 12 built-in assert, FFmpeg/FFprobe.

**Spec:** docs/superpowers/specs/2026-08-18-berkeley-power-can-design.md

## Global Constraints

- Do not run Git commands.
- Do not open CAN devices, configure motors, calibrate joints, or start a real controller.
- The page must work offline without third-party dependencies or network requests.
- Final HTML must be under docs/design.
- Preserve the user's supplied media as local derivatives; distinguish media contents from user instructions.
- Do not present undetermined protection ratings as final values.

---

### Task 1: Power calculator contract

**Files:**
- Create: tests/test_power_can_calculator.cjs
- Create: docs/design/berkeley_humanoid_power_can.js

**Interfaces:**
- Produces: calculatePower(voltage, currentLimit, configuredPower, acCap = 200)
- Produces: getTestState(stateName)

- [x] **Step 1: Write the failing Node test**

The test imports the not-yet-created browser module and verifies hand-calculated cases:
22 V at 15 A and 350 W is capped to 200 W / 9.0909 A; 22 V at 4 A is capped to
88 W / 4 A; 25.19 V is below the hard ceiling while 25.2 V is prohibited; values below the
confirmed 3S range are unsupported; an unknown test state throws.

- [x] **Step 2: Verify the test fails for the intended reason**

Run: node tests/test_power_can_calculator.cjs

Expected: failure because docs/design/berkeley_humanoid_power_can.js does not exist.

- [x] **Step 3: Implement the smallest pure calculation API**

Validate all numeric inputs as finite and positive. Return voltage, availablePower,
availableCurrent, bottleneck, forbiddenVoltage and voltageClass. Export through
module.exports in Node and attach the same API to globalThis.PowerCan in a browser.

getTestState accepts off, logic, motor and stand and returns the approved Chinese title,
status and restriction copy for that state.

- [x] **Step 4: Verify green**

Run: node tests/test_power_can_calculator.cjs

Expected: all calculator and state tests pass.

### Task 2: Media derivatives and page

**Files:**
- Create: docs/design/assets/power_can/robot_walkthrough.mp4
- Create: docs/design/assets/power_can/robot_poster.jpg
- Create: docs/design/assets/power_can/d6_power_mode.mp4
- Create: docs/design/assets/power_can/d6_poster.jpg
- Create: docs/design/assets/power_can/robot_captions.vtt
- Create: docs/design/assets/power_can/d6_captions.vtt
- Create: docs/design/assets/power_can/pc_adapter.jpg
- Create: docs/design/assets/power_can/usb_hub.png
- Create: docs/design/berkeley_humanoid_power_can.html
- Modify: docs/design/berkeley_humanoid_power_can.js

**Interfaces:**
- Consumes: globalThis.PowerCan.calculatePower and getTestState.
- Produces: offline page sections identified by overview, architecture, calculator, can, bom,
  commissioning, evidence and sources.

- [x] **Step 1: Convert and copy local media**

Use FFmpeg to transcode both HEVC videos to H.264 yuv420p with AAC audio and create JPEG posters.
Copy the two supplied photos without editing their informational contents.

- [x] **Step 2: Create the semantic HTML and inline SVG**

Implement the approved common-bus power tree, independent PC branch, two linear CAN buses,
future battery tree, CAN ID tables, categorized BOM, staged checklist, media evidence and
direct primary-source links. Include the explicit prohibitions and measurement gates from the spec.

- [x] **Step 3: Add minimal DOM bindings**

Bind architecture mode buttons, test-state buttons, calculator inputs, component highlights,
BOM filters and checklist progress. Set aria-pressed, aria-live and hidden states correctly.

- [x] **Step 4: Check JavaScript and calculator behavior**

Run: node --check docs/design/berkeley_humanoid_power_can.js

Run: node tests/test_power_can_calculator.cjs

Expected: syntax check exits 0 and all tests pass.

### Task 3: Offline acceptance and reflection

**Files:**
- Modify if findings require it: docs/design/berkeley_humanoid_power_can.html
- Modify if findings require it: docs/design/berkeley_humanoid_power_can.js
- Modify if findings require it: tests/test_power_can_calculator.cjs

**Interfaces:**
- Consumes: the complete page and local assets.
- Produces: a verified offline deliverable and three independent review reports.

- [x] **Step 1: Run static offline checks**

Parse HTML with the Python standard library, resolve every local src and poster path,
and fail on missing assets, duplicate IDs, remote script/style/font dependencies or missing
alt/aria-label text. Use FFprobe to confirm both videos are H.264 with browser-compatible pixel format.

- [x] **Step 2: Run three independent reviews**

Ask separate reviewers to check: power and regenerative safety; CAN termination, grounding and mapping;
interaction, responsive layout and accessibility. Reviewers read the approved spec and actual files.

- [x] **Step 3: Fix all critical and important findings**

For calculator or state behavior fixes, first add a failing Node test and observe the expected failure.
For prose, CSS or media fixes, patch the page directly and rerun the static checks.

- [x] **Step 4: Perform fresh final verification**

Run the Node syntax/test commands, HTML offline checker and FFprobe checks again. Re-read every
acceptance criterion from the spec and record any remaining limitations in the handoff.

No commit step is included because the user explicitly prohibited Git.
