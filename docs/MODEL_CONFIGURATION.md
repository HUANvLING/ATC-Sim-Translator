# 云 ASR 和大模型配置教程

本教程以阿里云百炼 / 千问为例。界面里的预设只是快速填表，保存时始终以输入框里的实际 URL、API Key、环境变量名和模型名为准。

## 准备 API Key

1. 进入阿里云百炼控制台，创建 API Key。
2. 推荐把 API Key 写入环境变量 `DASHSCOPE_API_KEY`。
3. 也可以直接填到应用设置页的 `API Key` 输入框。点击保存后会写入 `settings.yaml`，下次启动继续读取。

## 云 ASR：千问 ASR

1. 打开设置页。
2. 在 `ASR 通用` 里把识别来源切到云 ASR。
3. 在 `云 ASR` 里选择预设 `千问 ASR Flash（北京）`。
4. 确认字段如下：

```yaml
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3-asr-flash"
```

## 翻译大模型：千问 3.6 Pro / Plus

1. 在 `翻译大模型` 里选择预设 `千问 3.6 Pro / Plus`。
2. 确认字段如下：

```yaml
provider: "qwen"
base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
api_key_env: "DASHSCOPE_API_KEY"
model: "qwen3.6-plus"
```

## 对话大模型：千问 3.6 Pro / Plus

1. 在 `对话大模型` 里选择预设 `千问 3.6 Pro / Plus`。
2. 使用和翻译大模型相同的 URL、API Key 环境变量和模型名即可。

## 完全自定义

如果要使用其他 OpenAI 兼容服务，选择 `自定义`，然后手动填写：

- `Base URL`
- `API Key 环境变量`
- `API Key`
- `模型`

点击 `保存设置` 后，应用会把这些值写入 `settings.yaml`。下次启动时会重新读取并恢复这些设置。
