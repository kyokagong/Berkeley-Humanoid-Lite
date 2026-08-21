"use strict";

const assert = require("assert").strict;
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const pagePath = path.resolve(__dirname, "../docs/design/berkeley_humanoid_power_can.html");
const scriptPath = path.resolve(__dirname, "../docs/design/berkeley_humanoid_power_can.js");
const pageDir = path.dirname(pagePath);
const html = fs.readFileSync(pagePath, "utf8");
const script = fs.readFileSync(scriptPath, "utf8");
const dom = new JSDOM(html, {
  pretendToBeVisual: true,
  runScripts: "outside-only",
  url: "file://" + pagePath,
});
const { document, Event } = dom.window;

dom.window.eval(script);
document.dispatchEvent(new Event("DOMContentLoaded", { bubbles: true }));

{
  const ids = new Set();
  document.querySelectorAll("[id]").forEach((element) => {
    assert.equal(ids.has(element.id), false, "duplicate id: " + element.id);
    ids.add(element.id);
  });
  ["verdict", "architecture", "calculator", "can", "bom", "commissioning", "evidence", "sources"].forEach(
    (id) => assert.ok(document.getElementById(id), "missing section: " + id),
  );
  assert.equal(document.querySelectorAll("[data-check]").length, 12);
  assert.equal(document.querySelectorAll("[data-check]:disabled").length, 3);
  document.querySelectorAll("img").forEach((image) => assert.ok(image.alt.trim(), "image missing alt"));
  document.querySelectorAll("video").forEach((video) => {
    assert.ok(video.hasAttribute("controls"), "video missing controls");
    assert.ok(video.getAttribute("poster"), "video missing poster");
    assert.ok(video.querySelector("track[kind='captions']"), "video missing captions track");
  });
  document.querySelectorAll("svg.system-diagram").forEach((svg) => {
    assert.equal(svg.getAttribute("role"), "group");
    assert.ok(svg.getAttribute("aria-describedby"));
  });
  document.querySelectorAll("script[src], img[src], video source[src], video track[src], video[poster]").forEach((element) => {
    const attribute = element.hasAttribute("poster") ? "poster" : "src";
    const value = element.getAttribute(attribute);
    assert.equal(/^https?:/i.test(value), false, "remote runtime dependency: " + value);
    assert.ok(fs.existsSync(path.resolve(pageDir, value)), "missing local asset: " + value);
  });
}

{
  assert.equal(document.getElementById("available-power").textContent, "200");
  assert.equal(document.getElementById("available-current").textContent, "9.1");

  const voltage = document.getElementById("voltage");
  voltage.value = "";
  voltage.dispatchEvent(new Event("input", { bubbles: true }));
  assert.equal(document.getElementById("available-power").textContent, "—");
  assert.equal(voltage.getAttribute("aria-invalid"), "true");

  voltage.value = "29";
  voltage.dispatchEvent(new Event("input", { bubbles: true }));
  assert.ok(document.getElementById("power-gauge").classList.contains("is-danger"));
  assert.match(document.getElementById("voltage-status").textContent, /禁止/);

  document.querySelector("[data-architecture='battery']").click();
  assert.equal(document.querySelector("[data-architecture-panel='ac']").hidden, true);
  assert.equal(document.querySelector("[data-architecture-panel='battery']").hidden, false);

  document.querySelector("[data-state='stand']").click();
  assert.equal(document.body.getAttribute("data-test-state"), "stand");
  assert.match(document.getElementById("state-indicator").textContent, /BLOCKED/);
  assert.match(document.getElementById("state-copy").textContent, /不行走/);

  const svgNode = document.querySelector("svg [data-component='d6']");
  svgNode.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  assert.ok(svgNode.classList.contains("is-highlighted"), "Enter should activate an SVG component");
  assert.equal(svgNode.getAttribute("aria-pressed"), "true");

  document.querySelector("[data-bom-filter='future']").click();
  document.querySelectorAll("#bom-table tbody tr").forEach((row) => {
    assert.equal(row.hidden, row.getAttribute("data-status") !== "future");
  });

  const firstCheck = document.querySelector("[data-check]");
  firstCheck.checked = true;
  firstCheck.dispatchEvent(new Event("change", { bubbles: true }));
  assert.equal(document.getElementById("check-progress").textContent, "1 / 9");
}

console.log("power/CAN page: offline structure and 6 interaction groups passed");
