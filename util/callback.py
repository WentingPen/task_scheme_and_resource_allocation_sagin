import torch
from typing import Any, Dict, Iterable, Optional, Union, Tuple
import threading

# 全局注册表与锁
_AGENT_REGISTRY: Dict[str, Any] = {}
_ENV_REGISTRY: Dict[str, Any] = {}
_AGENT_ENV_MAP: Dict[str, str] = {}  # agent_id -> env_id
_LOCK = threading.RLock()


# ==================== Agent 注册 ====================
def register_agent(agent: Any, env: Any = None, *, override: bool = False) -> None:
    """
    注册单个 Agent 到全局注册表，并可选关联其环境。
    
    Args:
        agent: Agent 实例，必须有 agent_id 属性
        env: 可选的 Env 实例，必须有 env_id 属性
        override: 是否允许覆盖已存在的 agent_id
    """
    agent_id = getattr(agent, "agent_id", None) or getattr(agent, "user_id", None) or getattr(agent, "server_id", None)
    if not isinstance(agent_id, str) or not agent_id:
        raise ValueError("agent must have a non-empty string attribute 'agent_id' (or 'user_id'/'server_id')")
    
    with _LOCK:
        if not override and agent_id in _AGENT_REGISTRY and _AGENT_REGISTRY[agent_id] is not agent:
            raise KeyError(f"agent_id '{agent_id}' already exists in registry")
        
        _AGENT_REGISTRY[agent_id] = agent
        
        # 如果提供了环境，同时注册环境并建立映射
        if env is not None:
            env_id = getattr(env, "env_id", None)
            if not isinstance(env_id, str) or not env_id:
                raise ValueError("env must have a non-empty string attribute 'env_id'")
            
            _ENV_REGISTRY[env_id] = env
            _AGENT_ENV_MAP[agent_id] = env_id
            
            # 双向引用
            agent.env = env
            env.agent = agent

def register_agents(agents: Iterable[Any], envs: Iterable[Any] = None, *, override: bool = False) -> None:
    """批量注册多个 Agent 及其对应的 Env。"""
    if envs is None:
        envs = [None] * len(list(agents))
    
    for agent, env in zip(agents, envs):
        register_agent(agent, env, override=override)

# ==================== Env 注册 ====================
def register_env(env: Any, agent: Any = None, *, override: bool = False) -> None:
    """
    注册单个 Env 到全局注册表，并可选关联其 Agent。
    Args:
        env: Env 实例，必须有 env_id 属性
        agent: 可选的 Agent 实例
        override: 是否允许覆盖
    """
    env_id = getattr(env, "env_id", None)
    if not isinstance(env_id, str) or not env_id:
        raise ValueError("env must have a non-empty string attribute 'env_id'")
    
    with _LOCK:
        if not override and env_id in _ENV_REGISTRY and _ENV_REGISTRY[env_id] is not env:
            raise KeyError(f"env_id '{env_id}' already exists in registry")
        
        _ENV_REGISTRY[env_id] = env
        
        # 如果提供了 Agent，建立映射
        if agent is not None:
            agent_id = getattr(agent, "agent_id", None) or getattr(agent, "user_id", None) or getattr(agent, "server_id", None)
            if not agent_id:
                raise ValueError("agent must have an id attribute")
            
            _AGENT_REGISTRY[agent_id] = agent
            _AGENT_ENV_MAP[agent_id] = env_id
            
            # 双向引用
            agent.env = env
            env.agent = agent


# ==================== 查询函数 ====================
def get_agent(agent_id: str) -> Optional[Any]:
    """通过 agent_id 获取已注册的 Agent。"""
    if not isinstance(agent_id, str) or not agent_id:
        return None
    with _LOCK:
        return _AGENT_REGISTRY.get(agent_id)


def get_env(env_id: str) -> Optional[Any]:
    """通过 env_id 获取已注册的 Env。"""
    if not isinstance(env_id, str) or not env_id:
        return None
    with _LOCK:
        return _ENV_REGISTRY.get(env_id)


def get_env_by_agent(agent_or_id: Union[Any, str]) -> Optional[Any]:
    """通过 Agent 或 agent_id 获取关联的 Env。"""
    agent_id = agent_or_id if isinstance(agent_or_id, str) else getattr(agent_or_id, "agent_id", None) or getattr(agent_or_id, "user_id", None) or getattr(agent_or_id, "server_id", None)
    if not agent_id:
        return None
    
    with _LOCK:
        env_id = _AGENT_ENV_MAP.get(agent_id)
        if env_id:
            return _ENV_REGISTRY.get(env_id)
    return None


def get_agent_by_env(env_or_id: Union[Any, str]) -> Optional[Any]:
    """通过 Env 或 env_id 获取关联的 Agent。"""
    env_id = env_or_id if isinstance(env_or_id, str) else getattr(env_or_id, "env_id", None)
    if not env_id:
        return None
    
    with _LOCK:
        # 反向查找
        for agent_id, mapped_env_id in _AGENT_ENV_MAP.items():
            if mapped_env_id == env_id:
                return _AGENT_REGISTRY.get(agent_id)
    return None


def get_all_agents() -> Dict[str, Any]:
    """获取所有已注册的 Agent。"""
    with _LOCK:
        return _AGENT_REGISTRY.copy()


def get_all_envs() -> Dict[str, Any]:
    """获取所有已注册的 Env。"""
    with _LOCK:
        return _ENV_REGISTRY.copy()


# ==================== 注销函数 ====================
def unregister_agent(agent_or_id: Union[Any, str]) -> None:
    """从注册表移除 Agent 及其关联。"""
    agent_id = agent_or_id if isinstance(agent_or_id, str) else getattr(agent_or_id, "agent_id", None) or getattr(agent_or_id, "user_id", None) or getattr(agent_or_id, "server_id", None)
    if not agent_id:
        return
    
    with _LOCK:
        _AGENT_REGISTRY.pop(agent_id, None)
        env_id = _AGENT_ENV_MAP.pop(agent_id, None)
        if env_id:
            _ENV_REGISTRY.pop(env_id, None)


def unregister_env(env_or_id: Union[Any, str]) -> None:
    """从注册表移除 Env 及其关联。"""
    env_id = env_or_id if isinstance(env_or_id, str) else getattr(env_or_id, "env_id", None)
    if not env_id:
        return
    
    with _LOCK:
        _ENV_REGISTRY.pop(env_id, None)
        # 移除所有指向该 env 的映射
        to_remove = [aid for aid, eid in _AGENT_ENV_MAP.items() if eid == env_id]
        for aid in to_remove:
            _AGENT_ENV_MAP.pop(aid, None)


def clear_registry() -> None:
    """清空所有注册表。"""
    with _LOCK:
        _AGENT_REGISTRY.clear()
        _ENV_REGISTRY.clear()
        _AGENT_ENV_MAP.clear()