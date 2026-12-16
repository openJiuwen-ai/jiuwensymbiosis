"""Register only the two read-only skill tools used by the step planner."""

from pathlib import Path

from jiuwensymbiosis.agent.abstractions import AgentRail, LocalFunction, ToolCard, ToolOutput
from jiuwensymbiosis.skills import SKILLS_DIR, list_skills

_DISCOVERY_SECTION = "jiuwensymbiosis.skill_discovery"
_DISCOVERY_HINT = (
    "需要技能时，先调用 list_skill 查询可用技能，再用 skill_tool 读取对应的 SKILL.md，按工作流调用机器人动作工具。"
)


class SkillUseRail(AgentRail):
    def __init__(
        self, *, skills_dir=SKILLS_DIR, skill_mode="auto_list", include_tools=False, capabilities=None
    ) -> None:
        super().__init__()
        if skill_mode != "auto_list" or include_tools:
            raise ValueError("Only read-only auto_list skill discovery is supported")
        self.skills_dir = Path(skills_dir)
        self.capabilities = None if capabilities is None else frozenset(capabilities)
        self._registered: dict[int, list[ToolCard]] = {}

    def init(self, agent):
        skills = {s.name: s for s in list_skills(self.skills_dir, capabilities=self.capabilities)}

        def list_skill(query: str = "") -> ToolOutput:
            catalogue = [
                {
                    "name": s.name,
                    "description": s.description,
                    "directory": str(s.md_path.parent),
                    "skill_md_path": str(s.md_path),
                }
                for s in skills.values()
            ]
            return ToolOutput(True, data={"skills": catalogue, "mode": "all"})

        def skill_tool(skill_name: str, relative_file_path: str | None = "SKILL.md") -> ToolOutput:
            if not isinstance(skill_name, str) or not skill_name.strip():
                return ToolOutput(False, error="skill_name must be a non-empty string")
            spec = skills.get(skill_name.strip())
            if spec is None:
                return ToolOutput(False, error=f"Skill not found: {skill_name}")
            # LocalFunction may materialize an omitted optional field as None.
            if relative_file_path is None:
                relative_file_path = "SKILL.md"
            if not isinstance(relative_file_path, str):
                return ToolOutput(False, error="relative_file_path must be a string")
            try:
                content = spec.read_file(relative_file_path.strip() or "SKILL.md")
            except (OSError, ValueError, RuntimeError):
                return ToolOutput(False, error="Invalid or unreadable skill file")
            # Core uses content verbatim in ToolMessage. Retain skill_content for API callers.
            return ToolOutput(
                True, data={"skill_directory": str(spec.md_path.parent), "skill_content": content, "content": content}
            )

        manager = agent.ability_manager
        definitions = (
            (
                list_skill,
                "列出可用技能，再用 skill_tool 读取工作流。",
                {"query": "可选任务描述，当前返回全部可用技能。"},
                [],
            ),
            (
                skill_tool,
                "读取指定技能的 SKILL.md 或技能目录内的参考文件。",
                {
                    "skill_name": "list_skill 返回的技能名称。",
                    "relative_file_path": "技能目录内的相对文件路径，省略或留空时读取 SKILL.md。",
                },
                ["skill_name"],
            ),
        )
        existing = {card.name for card in manager.list()}
        for func, *_ in definitions:
            if func.__name__ in existing:
                raise ValueError(f"Duplicate tool: {func.__name__}")

        cards = self._registered[id(agent)] = []
        try:
            for func, description, fields, required in definitions:
                schema = {
                    "type": "object",
                    "properties": {key: {"type": "string", "description": text} for key, text in fields.items()},
                    "required": required,
                }
                card = ToolCard(name=func.__name__, description=description, input_params=schema)
                tool = LocalFunction(card=card, func=func)
                manager.add_ability(tool.card, tool)
                cards.append(tool.card)
            agent.add_prompt_builder_section(_DISCOVERY_SECTION, _DISCOVERY_HINT, priority=90)
        except BaseException:
            self.uninit(agent)
            raise

    def uninit(self, agent):
        """Drop only this registration, including when the agent remains live."""
        cards = self._registered.get(id(agent))
        if cards is None:
            return
        manager = agent.ability_manager
        current = {card.name: card for card in manager.list()}
        for card in cards:
            if current.get(card.name) is card:
                manager.remove_ability(card.name)
        agent.add_prompt_builder_section(_DISCOVERY_SECTION, None, priority=90)
        del self._registered[id(agent)]
