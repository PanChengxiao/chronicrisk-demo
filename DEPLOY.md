# 部署到 Streamlit Community Cloud（公网可用）

目标：把这个项目变成一个任何人打开链接就能用的网页——左边选病种、逐个填指标、点「预测」出概率和风险分级。

> 最后一步「点 Deploy」必须用你自己的 GitHub + Streamlit 账号完成（我不能替你登录），其余配置已经全部就绪。

---

## 0. 仓库里必须有的东西

```
streamlit_app.py          ← 公网版入口（单页），Main file path 填它
requirements.txt          ← Cloud 按它装依赖（只有 streamlit/sklearn/pandas/numpy）
configs/config.toml       ← 字段契约：标签、单位、取值范围
data/raw/heart.csv        ← 303 例
data/raw/pima.csv         ← 768 例
src/                      ← 数据/特征/模型/推理四层
.streamlit/config.toml    ← 主题
```

**不要**上传：`.deps/`（529 MB 本地依赖）、`outputs/models/*.joblib`（1.8 MB，云上会自己训练）。

`streamlit_app.py` 在**仓库根目录**，所以 `src` 能作为包被 import；`.gitignore` 已经把 `.deps`、`outputs/models`、`__pycache__` 排除掉了。

---

## 1. 传到 GitHub

**准备**：把 `chronic-risk-src.zip` 解压到一个普通文件夹（路径里别有中文和空格，例如 `D:\cr-demo`）。解压后 `streamlit_app.py` 就在这一层——**这一层就是仓库根目录**。

**方式 A：网页上传（不用装 git，推荐）**

1. 登录 github.com（没账号先注册，邮箱验证一下）
2. 右上角 `+` → `New repository`
3. 填 Repository name：`chronic-risk-demo`；选 **Public**；**不要**勾 "Add a README file"；点 `Create repository`
4. 新仓库页面点 `uploading an existing file`（或 `Add file` → `Upload files`）
5. 打开解压后的文件夹，`Ctrl+A` 全选，**拖进**网页的虚线上传区

   > 拖的是文件夹里的内容，不是文件夹本身。判断方法：上传列表里应该直接看到 `streamlit_app.py`、`src/`、`data/`，而不是一个 `cr-demo/` 开头的前缀。
   > `.deps/`（529 MB）不要上传，它本来就是为了本机跑得快才存在的。
6. 页面底部点 `Commit changes`

**方式 B：命令行**

```bash
cd 解压后的目录
git init
git add .
git commit -m "chronic disease risk demo"
git branch -M main
git remote add origin https://github.com/<你的用户名>/chronic-risk-demo.git
git push -u origin main
```

**检查**：刷新仓库首页，第一层应该看到 `streamlit_app.py`、`src`、`configs`、`data`、`requirements.txt` 和一个 `.streamlit` 文件夹。如果它们被套在一个子文件夹里，后面 Main file path 就要写成 `子文件夹名/streamlit_app.py`。

---

## 2. 在 Streamlit Cloud 建应用

1. 打开 <https://share.streamlit.io>，用 **GitHub 账号**登录（Sign in with GitHub），授权读仓库
2. 点 `Create app` / `New app`
3. 填三项：
   - **Repository**：`<你的用户名>/chronic-risk-demo`
   - **Branch**：`main`
   - **Main file path**：`streamlit_app.py` ← 就是根目录这个文件
4. （可选）`Advanced settings` → Python version 选 **3.12**
5. 点 `Deploy!`

第一次构建约 1–3 分钟（装四个库），构建日志里能看到 pip 安装过程。

---

## 3. 首次访问会发生什么

- 页面第一次被打开时，`@st.cache_resource` 会在内存里训练两个病种（LR + RF），耗时约 **10 秒**，页面顶部有 spinner 提示「首次访问，正在训练……」
- 之后同一进程内所有访问都直接复用，秒开
- 应用休眠后再访问会重新训练一次（Community Cloud 空闲约 15 分钟会休眠）
- **不在仓库里放模型文件**是故意的：pickle 跨库版本很容易炸，云上重训反而最稳，而且随机种子固定（42），结果与本地一致

---

## 4. 验收：部署成功应该看到什么

打开链接后按这三步核对，全对说明部署没问题：

| 操作 | 预期结果 |
|---|---|
| 什么都不填，直接点「预测」 | 心脏病 · 风险概率 **约 28.6%** · 低风险 · 阴性（阈值 0.32） |
| 展开「不知道怎么填」，点「填入高风险示例」再点预测 | 心脏病 · **约 97.2%** · 高风险 · 阳性 |
| 侧边栏切到「糖尿病」，点「填入高风险示例」再点预测 | 糖尿病 · **约 99.3%** · 高风险 · 阳性（阈值 0.40） |

数值完全一致说明训练用的是同一份数据、同一个随机种子（42）。

## 5. 页面长什么样

- **侧边栏**：疾病选择（心脏病 / 糖尿病）、当前模型信息（主模型、阈值、测试 AUC / 召回、样本量）、数据来源与免责说明
- **主区**：按字段契约逐项渲染输入框（心脏病 13 项、糖尿病 8 项），每项都有单位、训练范围提示
- **预测按钮**：点一下给出概率、低/中/高风险分级、进度条、判定说明
- **额外**：两个示例按钮（低风险 / 高风险各一组，演示用）、Top 影响因素表（把指标换成人群基线后的概率变化）、输入越界提示

风险分级口径：`< 33%` 低、`33%–66%` 中、`≥ 66%` 高；是否判阳由各病种验证集定出来的阈值（心脏病 0.32、糖尿病 0.40）决定，两者分开显示，避免混淆「概率」和「判定」。

---

## 6. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Main file path 填错了（应在仓库根目录的 `streamlit_app.py`），或 `src/` 没上传成功 |
| `FileNotFoundError: data/raw/heart.csv` | 两个 CSV 没上传，重新上传 `data/raw/` |
| 构建卡在 `Installing dependencies` | 正常，首次装 scikit-learn 需要 1–3 分钟 |
| 打开是空白 + `Please wait...` | 正在训练模型，等 10 秒 |
| 想换成三模型横评 | 把 `requirements.txt` 里的 xgboost 加回去（构建变慢约 1 分钟，两个病种的主模型其实仍是 RF / LR） |
| 想改判定阈值 | 改 `configs/config.toml` 里 `threshold_policy` / `recall_floor`，push 后自动重新部署 |
| 想隐藏「示例数据」按钮 | 删掉 `streamlit_app.py` 里 `PRESETS` 那段 |

---

## 7. 公开前的三件事

1. **不要输入真实患者数据**：这是公开演示页，输入内容会经过第三方托管服务。
2. **页面已带免责声明**，但汇报时也要口头说明：模型训练于 303 / 768 例公开数据，无外部验证，**不是医疗器械**。
3. **链接可以随便发**，但 Community Cloud 的应用休眠后首次打开会有 10 秒训练时间，发给别人时提醒一句。

---

## 8. 备选：不依赖 Streamlit Cloud

如果之后想让它在自己服务器上跑：

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0
```

内网访问用 `http://<机器IP>:8501`；要公网访问需要反代（nginx / Caddy）+ 域名。
