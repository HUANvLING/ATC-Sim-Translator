# 开发状态总览

## 已实现的开发步骤

1. 项目骨架：完成。
2. 配置管理：完成，支持 YAML 和 API key 环境变量脱敏。
3. 日志系统：完成基础 `configure_logging`，按 session 创建目录。
4. 音频设备枚举：完成，支持 PyAudioWPatch 和 SoundCard fallback。
5. 系统音频采集：完成 PyAudioWPatch loopback 录制到 16 kHz mono WAV。
6. VAD 与分段：完成能量 VAD fallback。
7. ASR 原型：完成 faster-whisper 接口和 fallback。
8. ASR Worker：完成后台队列 worker。
9. 呼号规范化：完成常见 airline callsign、数字读法、误识别映射。
10. 呼号门控：完成完整命中、尾号上下文、其他航班忽略、待确认状态。
11. 指令初筛：完成 climb、descend、turn、contact、squawk、runway、speed。
12. LLMClient：完成 OpenAI 兼容 Chat Completions 客户端。
13. JSON Schema：完成 Pydantic `ATCInstruction`。
14. 翻译与结构化：完成规则版 fallback，LLM 可接入。
15. 本地状态存储：完成 SQLite。
16. PySide6 主界面：完成可输入文本并刷新指令卡/时间线的原型。
17. 人工确认流程：数据模型支持 confirmed/pending/ignored/rejected，UI 原型展示待扩展。
18. 回复生成：完成标准英文回读生成和基础校验。
19. TTS 合成：完成 Piper 接口和 fallback WAV。
20. 虚拟麦克风输出：完成默认设备播放入口，VB-CABLE/VoiceMeeter 由系统路由。
21. 回放测试工具：完成 `atc-run-pipeline --wav`。
22. 性能优化：完成异步 ASR worker、超时降级、队列结构雏形。
23. 打包发布：未生成安装包，但项目入口已集中在 console scripts，便于 PyInstaller/Nuitka 接入。
24. Beta 验收：自动化测试已覆盖核心逻辑；真实飞行场景仍需录音样本验证。

## 重要说明

本轮交付是可运行原型，不是生产级飞行插件。真实 ASR 质量、VAD 阈值、虚拟麦克风路由、UI 操作流和打包安装仍需要基于实际 MSFS/X-Plane/VATSIM 音频测试继续调优。
