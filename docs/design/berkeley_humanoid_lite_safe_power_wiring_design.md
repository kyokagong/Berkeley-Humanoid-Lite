# Berkeley Humanoid Lite 下肢安全供电与过载保护接线设计规范

## 1. 概述与设计背景

在 Berkeley Humanoid Lite 机器人的早期单关节实测中，曾发生“大腿受阻/冲限位后电机堵转、裸板电调与电机急剧积热产生焦味、CAN 通信因地回路倒灌瘫痪”的电气事故。

为了杜绝设备损坏与起火隐患，本设计文档系统规范了：
1. **HOTA D6 Pro 交流供电模式的真实输出安全定额**（电压、电流、功率上限）。
2. **KUOYUH 16 系列手动复位过载断路器的正确选型与主回路接线**。
3. **单腿 6 电机母线安全动力分线拓扑与分级快熔保险设计**。
4. **ST B-G431B-ESC1 裸板电调与电机的安全功率/力矩软件限制**。

---

## 2. HOTA D6 Pro 供电参数安全定额

### 2.1 硬件物理瓶颈分析
- **AC 220V 供电硬上限**：HOTA D6 Pro 在插市电 220V 交流时，其内部开关电源的总功率上限为 **200 W**（单通道最大 200 W，双通道合计最大 200 W）。
- 虽然固件界面允许调至 `350 W / 15 A`，但物理变压器无法提供该功率。若负载索要超过 200 W，D6 Pro 会发生严重的**电压跌落（Voltage Sag）**或**过载打嗝保护（Hiccup Protection）**，导致电调内部 3.3V 逻辑供电瞬间复位、CAN 通信中断。

### 2.2 推荐调试输出参数表

| 参数项 | 推荐设定值 | 极限允许范围 | 设定依据与安全原因 |
| :--- | :--- | :--- | :--- |
| **母线电压 (Voltage)** | **22.0 V** | 20.0 V ~ 22.2 V | • 对应 6S 锂电标称电压（3.67V/Cell）；<br>• **严禁设 24V~25.2V**：D6 Pro 无法吸收电机减速产生的反电动势（无制动吸收功能）。留出 3.2V 安全裕量防止过压击穿电调电容。 |
| **限流值 (Current Limit)** | **8.0 A** | 6.0 A ~ 9.0 A | • $200\text{ W} / 22.0\text{ V} \approx 9.09\text{ A}$ 真实物理上限；<br>• 设 8.0 A 确保电源始终处于线性稳压区；<br>• 悬空单关节抬腿电流通常 $\le 2\text{ A}$，超 8A 说明已卡死，应立刻降压限流而不是持续放水 15A 烧板。 |
| **功率限制 (Power Limit)** | **180 W** | 150 W ~ 200 W | • 匹配 AC 供电能力，留出 10% 热稳定性裕量，防止电源自身过热关机。 |

```mermaid
graph LR
    AC[220V AC 市电] --> D6[HOTA D6 Pro 交流供电模式]
    subgraph D6 Pro 安全参数窗口
        V[电压: 22.0 V<br>留 3.2V 回生制动裕量]
        I[电流: 8.0 A<br>避开 200W 欠压暴跌区]
        P[功率: 180 W<br>变压器安全负荷]
    end
    D6 --> V
    D6 --> I
    D6 --> P
```

---

## 3. KUOYUH 16 系列过载保护器接线规范

用户选用的过载保护器为 **台湾 KUOYUH 16 系列 48/32/24VDC 手动复位车用/船用防水断路器**：

![KUOYUH 16 系列过载保护器](assets/power_can/kuoyuh_breaker.png)

### 3.1 保护器电气特性与选型评估
1. **热脱扣特性（Thermal Trip）**：
   - 内部为双金属片热变形结构，脱扣时间随过载倍数非线性变化：
     - $100\%$ 额定电流：永不动作；
     - $150\%$ 额定电流：数十秒至数分钟动作；
     - $200\%$ 额定电流：数秒至数十秒动作；
     - $500\%$ 严重短路：数百毫秒快速弹开。
2. **手动急停与硬断开功能**：
   - 带有**黄色手动跳闸小按钮**和**复位拨杆**。
   - **重大安全价值**：当上位机失控或电机冒烟时，可一键按下黄色按键实现**物理毫秒级主回路硬切断**，作为第一道机械急停防线。
3. **选型规格建议**：
   - 当前 D6 Pro 交流供电阶段（总电流 $\le 9\text{ A}$）：若选用 **30A** 规格，在 8A 正常甚至堵转工况下断路器**不会热脱扣**，其核心作用是**“手动急停断开闸”**与**“严重短路硬防线”**。
   - 建议在未来升级 6S 动力电池（放电可达 60A+）时保留 30A/40A 规格。

### 3.2 保护器严格接线原则（极性与位置）

> [!CAUTION]
> **断路器必须串联在正极（+）回路中，绝对严禁串联在负极（-）！**
> 若断开负极，正极 22V 高压依然连通，所有电调的动力地断开后，大电流会沿 **CAN GND 细线和上位机 USB 地线** 寻找回路倒灌，造成通信板与电脑主板瞬间起火烧毁！

#### 螺栓端子定义与接线方式
保护器底座有两个大电流铜螺栓端子（通常标注为 **BAT / LINE** 与 **AUX / LOAD**）：
- **BAT (LINE / 进线端)**：连接 **D6 Pro 正极（红线 XT60）**。
- **AUX (LOAD / 出线端)**：连接通向机器人电机的 **动力母线正极分配排（PDB Positive）**。

```mermaid
graph LR
    D6_POS[D6 Pro 22V 正极] -->|14AWG 硅胶红线| BREAKER_IN[KUOYUH 断路器<br>BAT / LINE 进线端]
    BREAKER_IN -->|双金属片 + 手动急停闸| BREAKER_OUT[KUOYUH 断路器<br>AUX / LOAD 出线端]
    BREAKER_OUT -->|14AWG 硅胶红线| PDB_POS[主动力分配板 PDB 正极汇流排]
    
    D6_NEG[D6 Pro 0V 负极] -->|14AWG 直连 绝不加开关| PDB_NEG[主动力分配板 PDB 负极汇流排]
    
    style BREAKER_IN fill:#faad14,stroke:#333,stroke-width:2px,color:#000
    style BREAKER_OUT fill:#faad14,stroke:#333,stroke-width:2px,color:#000
    style PDB_POS fill:#ff4d4f,stroke:#333,stroke-width:2px,color:#fff
    style PDB_NEG fill:#1890ff,stroke:#333,stroke-width:2px,color:#fff
```

---

## 4. 单腿 6 电机安全动力拓扑与分级保护

为消除多级转接线引起的接触电阻过大与地回路干扰，严禁使用“XT60 1分2 再 1分6”的简易飞线，必须采用**“主断路器 + 分路汽车插片快熔保险 + 铜排星型并联”**的标准化动力分配架构：

```mermaid
graph TD
    subgraph 一级保护: 主电源与物理断路器
        D6_P[D6 Pro 22.0V +] -->|14AWG 粗线| CB[KUOYUH 30A 断路器<br>兼做手动急停闸]
        D6_N[D6 Pro 0V -] -->|14AWG 粗线 直连低阻母地| PDB_N[PDB 动力负极汇流排]
        CB -->|14AWG| PDB_P[PDB 动力正极汇流排]
    end

    subgraph 二级保护: 6 支路快熔分流保险丝
        PDB_P --> FUSE1[支路保险 1: 5A] --> M1[左髋横滚 Joint 10 / CAN 1]
        PDB_P --> FUSE2[支路保险 2: 5A] --> M2[左髋航向 Joint 11 / CAN 3]
        PDB_P --> FUSE3[支路保险 3: 5A] --> M3[左髋俯仰 Joint 12 / CAN 5 ⭐]
        PDB_P --> FUSE4[支路保险 4: 7.5A] --> M4[左膝俯仰 Joint 13 / CAN 7]
        PDB_P --> FUSE5[支路保险 5: 5A] --> M5[左踝俯仰 Joint 14 / CAN 11]
        PDB_P --> FUSE6[支路保险 6: 5A] --> M6[左踝横滚 Joint 15 / CAN 13]
    end

    subgraph 动力负线与隔离总线
        M1 & M2 & M3 & M4 & M5 & M6 -->|独立 18AWG 粗黑线星型回流| PDB_N
        
        ISO_CAN[隔离型 USB-CAN 适配器<br>如 CANable 隔离版] -.->|差分信号 CANH / CANL<br>切断信号地倒灌| M1 & M2 & M3 & M4 & M5 & M6
    end

    style CB fill:#faad14,stroke:#333,stroke-width:2px,color:#000
    style FUSE3 fill:#ff7875,stroke:#333,stroke-width:2px,color:#fff
    style ISO_CAN fill:#52c41a,stroke:#333,stroke-width:2px,color:#fff
```

### 4.1 支路保险丝的核心保护机制
- **选择性跳闸（Selective Coordination）**：
  在 6 个电机的正极输入端分别串入一个 **5A（膝关节可为 7.5A）标准汽车中号插片保险丝（Mini/ATO Fuse）**。
- **事故切除效果**：
  若 5 号电机再次发生冲限位堵转或 MOSFET 击穿短路，5A 保险丝会在 **200~400ms 内主动熔断**。
  仅单电机断电，**主电源不掉电、其余 5 个电机不受冲击、更不会大面积冒焦烟**。

---

## 5. 电机安全功率软件定额与代码级保护

ST B-G431B-ESC1 裸板在密闭、无强迫风冷条件下的**热稳定极限持续电流仅为 5.0 A**。

### 5.1 安全控制参数基准表

| 参数名 | 默认激进值（导致事故） | 安全推荐值（悬空调试） | 作用与约束 |
| :--- | :--- | :--- | :--- |
| **`torque_limit`** | `3.0 ~ 5.0 Nm` | **`0.8 ~ 1.0 Nm`** | 悬空抬腿只需克服小腿重力（$\approx 0.4\text{ Nm}$）。限制在 1.0 Nm 可将电机最大相电流锁定在 8.5A 以内。 |
| **`position_kp`** | `20.0 ~ 50.0` | **`8.0 ~ 10.0`** | 降低刚度，避免撞击或卡阻时高频振荡碰撞齿轮箱。 |
| **`position_kd`** | `2.0` | **`0.8 ~ 1.0`** | 阻尼匹配，防止超调。 |
| **`velocity_limit`** | `1.0 ~ 20.0 rad/s` | **`0.5 rad/s`** | 慢速运动，便于肉眼观察并在异样时立即人工急停。 |
| **`i_limit` (固件)** | `20.0 A` | **`8.0 A`** | 硬件底层限流，杜绝超温碳化风险。 |

### 5.2 软件看门狗（Stall Protection Watchdog）实现规范

在主控脚本（如 `left_leg_web.py`）控制循环中，必须增加动态堵转检测。一旦目标发出但关节卡阻超 200ms，立即自动卸力，避免持续通电烘烤：

```python
# 软件安全防护拦截逻辑
MAX_ALLOWED_ERROR_RAD = math.radians(2.0)  # 最大允许跟踪滞后误差: 2度
STALL_TIMEOUT_SECONDS = 0.25               # 堵转容忍时间: 250毫秒

def safety_watchdog_step(self, now: float) -> None:
    if not self.armed or not self.moving:
        self._stall_start_time = None
        return

    # 1. 跟踪误差监控 (撞限位或受阻时，偏差会急剧增大)
    tracking_error = abs(float(self.commanded[0] - self.measured[0]))
    if tracking_error > MAX_ALLOWED_ERROR_RAD:
        if self._stall_start_time is None:
            self._stall_start_time = now
        elif now - self._stall_start_time > STALL_TIMEOUT_SECONDS:
            # 自动熔断：切换到阻尼或空闲状态
            self._emergency_locked(
                f"【安全熔断】关节运动受阻（误差 {math.degrees(tracking_error):.1f}° 持续超 250ms），已紧急卸力！"
            )
            return
    else:
        self._stall_start_time = None
```

---

## 6. 逐级通电与调试验收检查清单

在每次修改硬件接线或开展真机调试前，必须严格按以下阶段顺序通电，严禁一键全部合闸：

```mermaid
flowchart TD
    S1[阶段 1: 全冷态万用表阻抗自检] -->|通过| S2[阶段 2: 逻辑供电与通信检查]
    S2 -->|通过| S3[阶段 3: 单支路限流动力通电]
    S3 -->|通过| S4[阶段 4: 极小力矩运动方向确认]
    
    subgraph 阶段 1 判据
        S1_1[测 PDB 正负极阻值 > 10kΩ]
        S1_2[测 5号ESC正负极不短路 0Ω]
        S1_3[测电机相间阻值对称 0.3~1.0Ω]
    end
    
    subgraph 阶段 2 判据
        S2_1[D6 Pro 输出 22V / 8A / 180W]
        S2_2[Mini-PC 开机, 启动 can0]
        S2_3[candump / ping 正常响应无 Error Frame]
    end
    
    subgraph 阶段 3 判据
        S3_1[按下 KUOYUH 断路器合闸]
        S3_2[只插 5号 5A 保险丝, 其余拔掉]
        S3_3[ESC 绿灯正常点亮, 静态电流 < 0.1A]
    end
    
    subgraph 阶段 4 判据
        S4_1[设定 torque_limit = 0.8 Nm]
        S4_2[手掰确认大腿向前抬角度变化方向]
        S4_3[微幅运动测试 1~2度, 手悬在黄色跳闸键上方防备]
    end

    S1 --- S1_1 & S1_2 & S1_3
    S2 --- S2_1 & S2_2 & S2_3
    S3 --- S3_1 & S3_2 & S3_3
    S4 --- S4_1 & S4_2 & S4_3
```

1. **冷态阻抗检查**：测量 PDB 正负极间、ESC 动力端正负极间，确认无击穿短路（0Ω）。
2. **电源预设**：开机前先检查 D6 Pro 屏幕确认电压为 `22.0V`、电流上限为 `8.0A`。
3. **隔离接入**：先接通控制逻辑，确认 CAN 通信报文干净无错误帧后，再合上动力断路器。
4. **单关节单保险**：初次调试单关节时，仅插入被测关节的 5A 保险丝，拔出其余关节保险丝，避免多关节不可控联动。
5. **急停防备**：调试运行全程，测试人员手指必须轻搭在 KUOYUH 断路器的黄色跳闸按钮上，一旦出现非预期异响立即按下切断。
