(function (root, factory) {
  "use strict";

  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.PowerCan = api;
  if (root && root.document) {
    root.document.addEventListener("DOMContentLoaded", function () {
      const document = root.document;
      const voltage = document.getElementById("voltage");
      const current = document.getElementById("current-limit");
      const power = document.getElementById("power-setting");
      const gauge = document.getElementById("power-gauge");
      const stateIndicator = document.getElementById("state-indicator");
      const stateTitle = document.getElementById("state-title");
      const stateCopy = document.getElementById("state-copy");
      let highlightedComponent = "";

      function each(selector, callback) {
        Array.prototype.forEach.call(document.querySelectorAll(selector), callback);
      }

      each("svg [role='button']", function (node) {
        node.setAttribute("aria-pressed", "false");
      });

      function updatePower() {
        try {
          const inputs = [voltage, current, power];
          if (!inputs.every(function (input) { return input.checkValidity(); })) {
            throw new RangeError("input outside supported display range");
          }
          const result = api.calculatePower(voltage.value, current.value, power.value);
          inputs.forEach(function (input) {
            input.setAttribute("aria-invalid", "false");
          });
          document.getElementById("available-power").textContent = result.availablePower.toFixed(0);
          document.getElementById("available-current").textContent = result.availableCurrent.toFixed(1);
          document.getElementById("selected-voltage").textContent = result.voltage.toFixed(1);
          document.getElementById("power-bottleneck").textContent = "理论瓶颈：" + result.bottleneck;
          document.getElementById("power-bar").style.width =
            Math.min(100, (result.availablePower / 350) * 100).toFixed(1) + "%";
          gauge.classList.toggle("is-danger", result.forbiddenVoltage);
          if (result.voltageClass === "unsupported") {
            document.getElementById("voltage-status").textContent =
              "不支持：低于本页由 3S–6S 规格确认的范围，不能视为正常调试电压。";
          } else if (result.forbiddenVoltage) {
            document.getElementById("voltage-status").textContent =
              "禁止：达到或超过 6S 满充 25.2 V；实际保护阈值必须更低并留有过冲裕量。";
          } else if (result.voltageClass === "upper-6s") {
            document.getElementById("voltage-status").textContent =
              "警戒：高于 6S 标称 22.2 V，回生裕量缩小。";
          } else {
            document.getElementById("voltage-status").textContent =
              result.voltage.toFixed(1) + " V 位于 6S 标称及以下调试区间。";
          }
        } catch (error) {
          gauge.classList.add("is-danger");
          [voltage, current, power].forEach(function (input) {
            input.setAttribute("aria-invalid", String(!input.checkValidity()));
          });
          document.getElementById("available-power").textContent = "—";
          document.getElementById("available-current").textContent = "—";
          document.getElementById("selected-voltage").textContent = "—";
          document.getElementById("power-bar").style.width = "0%";
          document.getElementById("power-bottleneck").textContent = "输入无效";
          document.getElementById("voltage-status").textContent =
            "电压限 1–29 V、电流限 1–15 A、功率限 40–350 W，且都必须为正数。";
        }
      }

      [voltage, current, power].forEach(function (input) {
        input.addEventListener("input", updatePower);
      });

      each("[data-architecture]", function (button) {
        button.addEventListener("click", function () {
          const selected = button.getAttribute("data-architecture");
          each("[data-architecture]", function (candidate) {
            candidate.setAttribute("aria-pressed", String(candidate === button));
          });
          each("[data-architecture-panel]", function (panel) {
            panel.hidden = panel.getAttribute("data-architecture-panel") !== selected;
          });
        });
      });

      each("[data-state]", function (button) {
        button.addEventListener("click", function () {
          const selected = button.getAttribute("data-state");
          const state = api.getTestState(selected);
          document.body.setAttribute("data-test-state", selected);
          each("[data-state]", function (candidate) {
            candidate.setAttribute("aria-pressed", String(candidate === button));
          });
          stateTitle.textContent = state.title;
          stateCopy.textContent = state.restriction;
          const labels = { selected: "SELECTED / ", conditional: "LIMITED / ", blocked: "BLOCKED / " };
          stateIndicator.textContent = labels[state.status] + state.title.replace("检查", "");
        });
      });

      function applyBomFilter(filter) {
        each("[data-bom-filter]", function (candidate) {
          candidate.setAttribute(
            "aria-pressed",
            String(candidate.getAttribute("data-bom-filter") === filter),
          );
        });
        each("#bom-table tbody tr", function (row) {
          row.hidden = filter !== "all" && row.getAttribute("data-status") !== filter;
        });
      }

      function setHighlight(component) {
        const next = highlightedComponent === component ? "" : component;
        highlightedComponent = next;
        if (next) applyBomFilter("all");
        each("[data-component]", function (element) {
          const selected = Boolean(next) && element.getAttribute("data-component") === next;
          element.classList.toggle("is-highlighted", selected);
          if (element.matches("svg [role='button']")) {
            element.setAttribute("aria-pressed", String(selected));
          }
        });
      }

      each("svg [data-component]", function (node) {
        node.addEventListener("click", function () {
          setHighlight(node.getAttribute("data-component"));
        });
        node.addEventListener("keydown", function (event) {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            setHighlight(node.getAttribute("data-component"));
          }
        });
      });

      each("[data-bom-filter]", function (button) {
        button.addEventListener("click", function () {
          const filter = button.getAttribute("data-bom-filter");
          setHighlight("");
          applyBomFilter(filter);
        });
      });

      const checks = document.querySelectorAll("[data-check]:not(:disabled)");
      function updateChecklist() {
        let complete = 0;
        Array.prototype.forEach.call(checks, function (checkbox) {
          if (checkbox.checked) complete += 1;
        });
        document.getElementById("check-progress").textContent = complete + " / " + checks.length;
        document.getElementById("check-progress-bar").style.width =
          (checks.length ? (complete / checks.length) * 100 : 0).toFixed(1) + "%";
      }
      Array.prototype.forEach.call(checks, function (checkbox) {
        checkbox.addEventListener("change", updateChecklist);
      });

      updatePower();
      updateChecklist();
    });
  }
})(typeof globalThis === "object" ? globalThis : this, function () {
  "use strict";

  function positiveNumber(value, name) {
    const number = Number(value);
    if (!Number.isFinite(number) || number <= 0) {
      throw new RangeError(name + " must be a finite positive number");
    }
    return number;
  }

  function calculatePower(voltage, currentLimit, configuredPower, acCap) {
    const v = positiveNumber(voltage, "voltage");
    const i = positiveNumber(currentLimit, "currentLimit");
    const configured = positiveNumber(configuredPower, "configuredPower");
    const ac = positiveNumber(acCap === undefined ? 200 : acCap, "acCap");
    const limits = [
      { value: v * i, label: "电流设置" },
      { value: configured, label: "D6 功率设置" },
      { value: ac, label: "AC 供电铭牌上限 " + ac + " W" },
    ];
    const availablePower = Math.min.apply(
      null,
      limits.map(function (limit) {
        return limit.value;
      }),
    );
    const bottleneck = limits.find(function (limit) {
      return limit.value === availablePower;
    }).label;
    const unsupportedVoltage = v < 11.1;
    const forbiddenVoltage = unsupportedVoltage || v >= 25.2;

    return {
      voltage: v,
      availablePower: availablePower,
      availableCurrent: availablePower / v,
      bottleneck: bottleneck,
      forbiddenVoltage: forbiddenVoltage,
      voltageClass: unsupportedVoltage
        ? "unsupported"
        : v >= 25.2
          ? "forbidden"
          : v > 22.2
            ? "upper-6s"
            : "nominal",
    };
  }

  const testStates = {
    off: {
      title: "断电检查",
      status: "selected",
      restriction: "仅表示你选择了断电检查视图；必须现场验电后，才可做极性、连续性和终端检查。",
    },
    logic: {
      title: "逻辑上电",
      status: "selected",
      restriction: "仅表示所选视图：PC、Hub 和 UCAN 可单独取电；执行器母线必须物理断开，不发送电机命令。",
    },
    motor: {
      title: "动力上电",
      status: "conditional",
      restriction: "机器人必须吊起；从单关节开始，观察母线电压、电流、CAN 错误和接头温升。",
    },
    stand: {
      title: "站立锁定",
      status: "blocked",
      restriction: "D6 阶段禁止脚接地、卸载站立、不行走、不自由站立；先配置并验证双向电源或制动斩波器与自动过压保护。",
    },
  };

  function getTestState(stateName) {
    if (!Object.prototype.hasOwnProperty.call(testStates, stateName)) {
      throw new RangeError("unknown test state: " + stateName);
    }
    return Object.assign({}, testStates[stateName]);
  }

  return {
    calculatePower: calculatePower,
    getTestState: getTestState,
  };
});
