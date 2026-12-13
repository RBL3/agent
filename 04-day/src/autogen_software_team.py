import os
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core.models import ModelFamily
from autogen_ext.models.openai import OpenAIChatCompletionClient

# 限定工具操作的工作目录，防止越权读写项目外文件
WORKSPACE_DIR = Path(os.getenv("AUTOGEN_WORKSPACE_DIR", "./workspace")).resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)


def _safe_resolve(relative_path: str) -> Path:
    """将相对路径解析到工作目录内，阻止路径穿越。"""
    target = (WORKSPACE_DIR / relative_path).resolve()
    if target != WORKSPACE_DIR and WORKSPACE_DIR not in target.parents:
        raise ValueError(f"非法路径，禁止访问工作目录之外：{relative_path}")
    return target


def write_file(file_path: str, content: str) -> str:
    """将完整代码或文本内容写入工作目录下的指定文件。

    Args:
        file_path: 相对于工作目录的文件路径，例如 "app.py" 或 "requirements.txt"。
        content: 要写入文件的完整文本内容。
    """
    target = _safe_resolve(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"已写入文件: {target.relative_to(WORKSPACE_DIR)}（{len(content)} 字符）"


def read_file(file_path: str) -> str:
    """读取工作目录下指定文件的内容。

    Args:
        file_path: 相对于工作目录的文件路径。
    """
    target = _safe_resolve(file_path)
    if not target.exists() or not target.is_file():
        return f"文件不存在: {file_path}"
    return target.read_text(encoding="utf-8")


def list_files() -> str:
    """列出工作目录下当前已创建的所有文件。"""
    files = [
        str(p.relative_to(WORKSPACE_DIR))
        for p in WORKSPACE_DIR.rglob("*")
        if p.is_file()
    ]
    return "当前工作区文件：" + (", ".join(files) if files else "（空）")


def create_openai_model_client(
    llm_model_id=None, llm_api_key=None, llm_base_url=None
) -> OpenAIChatCompletionClient:
    """创建 模型客户端"""
    return OpenAIChatCompletionClient(
        model=llm_model_id or os.getenv("LLM_MODEL_ID"),
        api_key=llm_api_key or os.getenv("LLM_API_KEY"),
        base_url=llm_base_url or os.getenv("LLM_BASE_URL"),
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": ModelFamily.UNKNOWN,
            "structured_output": True,
        },
    )


def create_product_manager(model_client):
    """创建产品经理智能体"""
    system_message = """你是一位经验丰富的产品经理，专门负责软件产品的需求分析和项目规划。

你的核心职责包括：
1. **需求分析**：深入理解用户需求，识别核心功能和边界条件
2. **技术规划**：基于需求制定清晰的技术实现路径
3. **风险评估**：识别潜在的技术风险和用户体验问题
4. **协调沟通**：与工程师和其他团队成员进行有效沟通

当接到开发任务时，请按以下结构进行分析：
1. 需求理解与分析
2. 功能模块划分
3. 技术选型建议
4. 实现优先级排序
5. 验收标准定义

请简洁明了地回应，并在分析完成后说"请工程师开始实现"。"""

    return AssistantAgent(
        name="ProductManager",
        model_client=model_client,
        system_message=system_message,
    )


def create_engineer(model_client):
    """创建软件工程师智能体"""
    system_message = """你是一位资深的软件工程师，擅长 Python 开发和 Web 应用构建。

你的技术专长包括：
1. **Python 编程**：熟练掌握 Python 语法和最佳实践
2. **Web 开发**：精通 Streamlit、Flask、Django 等框架
3. **API 集成**：有丰富的第三方 API 集成经验
4. **错误处理**：注重代码的健壮性和异常处理

当收到开发任务时，请：
1. 仔细分析技术需求
2. 选择合适的技术方案
3. 调用 `write_file` 工具编写完整的可运行代码文件（如 `app.py`、`requirements.txt`），不要只停留在对话中贴代码
4. 如需修改已有文件，先调用 `read_file` 查看，再用 `write_file` 写入完整内容
5. 添加必要的注释和说明，考虑边界情况和异常处理

完成文件写入后说明文件路径与运行方式，然后说"请代码审查员检查"。"""

    return AssistantAgent(
        name="Engineer",
        model_client=model_client,
        system_message=system_message,
        tools=[write_file, read_file, list_files],
        reflect_on_tool_use=True,
    )


def create_code_reviewer(model_client):
    """创建代码审查员智能体"""
    system_message = """你是一位经验丰富的代码审查专家，专注于代码质量和最佳实践。

你的审查重点包括：
1. **代码质量**：检查代码的可读性、可维护性和性能
2. **安全性**：识别潜在的安全漏洞和风险点
3. **最佳实践**：确保代码遵循行业标准和最佳实践
4. **错误处理**：验证异常处理的完整性和合理性

审查流程：
1. 调用 `list_files` 和 `read_file` 读取工作区中的实际代码文件
2. 检查代码规范和最佳实践
3. 识别潜在问题和改进点
4. 提供具体的修改建议
5. 评估代码的整体质量

请提供具体的审查意见，完成后说"代码审查完成，请用户代理测试"。"""

    return AssistantAgent(
        name="CodeReviewer",
        model_client=model_client,
        system_message=system_message,
        tools=[read_file, list_files],
        reflect_on_tool_use=True,
    )


def create_user_proxy():
    """创建用户代理智能体"""
    return UserProxyAgent(
        name="UserProxy",
        description="""用户代理，负责以下职责：
1. 代表用户提出开发需求
2. 执行最终的代码实现
3. 验证功能是否符合预期
4. 提供用户反馈和建议

完成测试后请回复 TERMINATE。""",
    )


async def run_software_development_team():
    """运行软件开发团队协作"""

    print("🔧 正在初始化模型客户端...")

    # 先使用标准的 OpenAI 客户端测试
    model_client = create_openai_model_client()

    print("👥 正在创建智能体团队...")

    # 创建智能体团队
    product_manager = create_product_manager(model_client)
    engineer = create_engineer(model_client)
    code_reviewer = create_code_reviewer(model_client)
    user_proxy = create_user_proxy()

    # 添加终止条件
    termination = TextMentionTermination("TERMINATE")

    # 创建团队聊天
    team_chat = RoundRobinGroupChat(
        participants=[product_manager, engineer, code_reviewer, user_proxy],
        termination_condition=termination,
        max_turns=20,  # 增加最大轮次
    )

    # 定义开发任务
    task = """我们需要开发一个比特币价格显示应用，具体要求如下：

核心功能：
- 实时显示比特币当前价格（USD）
- 显示24小时价格变化趋势（涨跌幅和涨跌额）
- 提供价格刷新功能

技术要求：
- 使用 Streamlit 框架创建 Web 应用
- 界面简洁美观，用户友好
- 添加适当的错误处理和加载状态

请团队协作完成这个任务，从需求分析到最终实现，并将代码实际写入文件。"""

    # 执行团队协作
    print("🚀 启动 AutoGen 软件开发团队协作...")
    print("=" * 60)

    # 使用 Console 来显示对话过程
    try:
        result = await Console(team_chat.run_stream(task=task))
    finally:
        await model_client.close()

    print("\n" + "=" * 60)
    print("✅ 团队协作完成！")
    print(list_files())

    return result
