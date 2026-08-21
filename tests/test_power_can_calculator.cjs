"use strict";

const assert = require("assert").strict;
const { calculatePower, getTestState } = require("../docs/design/berkeley_humanoid_power_can.js");

{
  const result = calculatePower(22, 15, 350);
  assert.equal(result.availablePower, 200);
  assert.ok(Math.abs(result.availableCurrent - 9.0909) < 0.0001);
  assert.equal(result.bottleneck, "AC 供电铭牌上限 200 W");
  assert.equal(result.forbiddenVoltage, false);
}

{
  const result = calculatePower(22, 4, 350);
  assert.equal(result.availablePower, 88);
  assert.equal(result.availableCurrent, 4);
  assert.equal(result.bottleneck, "电流设置");
}

assert.equal(calculatePower(25.19, 1, 40).forbiddenVoltage, false);
assert.equal(calculatePower(25.2, 1, 40).forbiddenVoltage, true);
assert.equal(calculatePower(29, 1, 40).voltageClass, "forbidden");
assert.equal(calculatePower(10, 1, 40).voltageClass, "unsupported");

assert.throws(() => calculatePower(0, 1, 40), RangeError);
assert.throws(() => calculatePower(22, Number.NaN, 40), RangeError);
assert.throws(() => calculatePower(22, 1, -1), RangeError);

assert.equal(getTestState("logic").status, "selected");
assert.equal(getTestState("stand").status, "blocked");
assert.match(getTestState("stand").restriction, /不行走/);
assert.match(getTestState("stand").restriction, /制动斩波|双向电源/);
assert.throws(() => getTestState("walk"), RangeError);

console.log("power/CAN calculator: 5 behavior groups passed");
