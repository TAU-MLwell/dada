"""Named components, and the registries that find them by name.

Every configurable stage of DADA is a **component**: an abstract base class (a *stage*, such as
``PlaneProjector`` or ``SignalFilter``) whose concrete subclasses are dataclasses. A subclass's
fields are its parameters, declared with ``param()`` so that each carries a description, a unit
and the range it must lie in. Each stage owns a ``Registry``, and ``@component("name")`` registers a
subclass under the name that a specification uses::

    @component("butterworth_lowpass")
    @dataclass(eq=False)
    class ButterworthLowPass(SignalFilter):
        order: int = param(4, doc="filter order", ge=1)
        cutoff_hz: float = param(3.5, doc="design cutoff", unit="Hz", gt=0)

A **specification** is the plain-data form of a component: its name alone, or a mapping with
``type`` and the parameters, nested where a parameter is itself a component::

    SignalFilter.from_spec({"type": "butterworth_lowpass", "cutoff_hz": 5.0})
    PlaneProjector.from_spec({"type": "flipped", "base": "pca"})

``from_spec`` checks the names, the parameters, their types and their ranges, and reports every
problem at once (``dada.errors.ConfigError``). ``to_spec`` gives the specification back.

**Plugins.** Another package adds a component without changing DADA by declaring an entry point in
the group of the stage, named as the component will be::

    [project.entry-points."dada.filters"]
    my_notch = "my_package.filters:NotchFilter"

Plugin names are listed from the installed packages' metadata without importing them, and a
plugin is imported only when a specification asks for it. A built-in name always wins over a
plugin of the same name, with a warning; two plugins with one name are an error.

Registered classes keep the constructor, attributes and behaviour they had in DADA 1.1:
``@dataclass(eq=False)`` adds a ``repr`` and introspectable fields, and keeps identity equality.
"""

from __future__ import annotations

import dataclasses
import difflib
import inspect
import numbers
import types
import typing
import warnings
from abc import ABC
from collections.abc import Callable, Mapping, Sequence
from dataclasses import MISSING, dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Any, ClassVar, Generic, Literal, TypeVar, Union, get_args, get_origin

from dada.errors import ConfigError, ConfigIssue, UnknownComponentError

T = TypeVar("T", bound="Component")
C = TypeVar("C", bound=type)
S = TypeVar("S", bound="type[Component]")
D = TypeVar("D")

Spec = str | Mapping[str, Any]


# ---------------------------------------------------------------- parameters


@dataclass(frozen=True)
class Interval:
    """The range a numeric parameter must lie in; ``None`` bounds are open."""

    gt: float | None = None
    ge: float | None = None
    lt: float | None = None
    le: float | None = None

    def violation(self, value: Any) -> str | None:
        """Why ``value`` is outside the range, or ``None`` when it is inside (or not a number)."""
        if not isinstance(value, int | float) or isinstance(value, bool):
            return None
        for bound, ok, text in (
            (self.gt, lambda b: value > b, "greater than"),
            (self.ge, lambda b: value >= b, "at least"),
            (self.lt, lambda b: value < b, "less than"),
            (self.le, lambda b: value <= b, "at most"),
        ):
            if bound is not None and not ok(bound):
                return f"must be {text} {bound:g}, got {value!r}"
        return None


def param(
    default: Any = MISSING,
    *,
    doc: str,
    unit: str | None = None,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
    default_factory: Callable[[], Any] | Any = MISSING,
) -> Any:
    """A component parameter: ``dataclasses.field`` with a description, a unit and a range.

    Args:
        default: The default value; omit it (and ``default_factory``) for a required parameter.
        doc: One-line description, used in error messages and documentation.
        unit: The unit, e.g. ``"Hz"`` or ``"g"``; ``None`` for a dimensionless or non-numeric value.
        gt: The value must be greater than this.
        ge: The value must be at least this.
        lt: The value must be less than this.
        le: The value must be at most this.
        default_factory: A function returning the default, for mutable defaults.
    """
    check = Interval(gt, ge, lt, le) if any(b is not None for b in (gt, ge, lt, le)) else None
    metadata = {"doc": doc, "unit": unit, "check": check}
    if default_factory is not MISSING:
        return dataclasses.field(default_factory=default_factory, metadata=metadata)
    return dataclasses.field(default=default, metadata=metadata)


@dataclass(frozen=True)
class ParamInfo:
    """What is known about one parameter of a component class."""

    name: str
    annotation: Any
    default: Any  # dataclasses.MISSING when the parameter is required
    doc: str = ""
    unit: str | None = None
    check: Interval | None = None

    @property
    def required(self) -> bool:
        """Whether a specification must give this parameter."""
        return self.default is MISSING


_PARAMS: dict[type, tuple[ParamInfo, ...]] = {}  # resolving type hints is slow; a class's parameters do not change


def params_of(cls: type) -> tuple[ParamInfo, ...]:
    """The parameters of a component class, in constructor order.

    For a dataclass these are its ``__init__`` fields (names starting with ``_`` excluded). A plugin
    may instead be a plain class whose ``__init__`` takes annotated parameters and stores each one
    under the same attribute name.
    """
    cached = _PARAMS.get(cls)
    if cached is None:
        cached = _PARAMS[cls] = _params_of(cls)
    return cached


def _params_of(cls: type) -> tuple[ParamInfo, ...]:
    hints = typing.get_type_hints(cls)
    if dataclasses.is_dataclass(cls):
        out = []
        for f in dataclasses.fields(cls):
            if not f.init or f.name.startswith("_"):
                continue
            default = f.default
            if default is MISSING and f.default_factory is not MISSING:
                default = f.default_factory()
            out.append(
                ParamInfo(
                    f.name,
                    hints.get(f.name, Any),
                    default,
                    f.metadata.get("doc", ""),
                    f.metadata.get("unit"),
                    f.metadata.get("check"),
                )
            )
        return tuple(out)
    plain: Any = cls  # a plain (non-dataclass) plugin class
    init_hints = typing.get_type_hints(plain.__init__)
    out = []
    for p in inspect.signature(plain).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or p.name.startswith("_"):
            continue
        default = MISSING if p.default is inspect.Parameter.empty else p.default
        out.append(ParamInfo(p.name, init_hints.get(p.name, Any), default))
    return tuple(out)


# ---------------------------------------------------------------- components


class Component(ABC):
    """A configurable stage of DADA, buildable from a specification.

    Concrete subclasses are dataclasses registered with ``@component``. Stage base classes (the
    direct subclasses of ``Component``) are marked with ``@stage``, which gives them a registry.

    Attributes:
        requires: Signal properties this component needs, e.g. ``{"gravity"}`` for a projector
            that estimates gravity from the window.
        removes: Signal properties this component removes from the signal.
    """

    _registry: ClassVar[Registry[Any]]
    requires: ClassVar[frozenset[str]] = frozenset()
    removes: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def from_spec(cls: type[T], spec: Spec, *, path: str = "") -> T:
        """Build a component from its specification, checking every name, type and range.

        Raises:
            ConfigError: listing every problem found.
        """
        obj = cls._registry.build(spec, path=path)
        if not isinstance(obj, cls):
            raise ConfigError([ConfigIssue(path, f"{cls._registry.name_of(type(obj))} is not a {cls.__name__}")])
        return obj

    def to_spec(self) -> dict[str, Any]:
        """The specification of this component: ``{"type": name, parameter: value, ...}``."""
        cls = type(self)
        return {"type": cls._registry.name_of(cls), **fields_spec(self)}

    def check_fs(self, fs: float) -> str | None:
        """Why this component cannot run at sampling rate ``fs``, or ``None`` if it can."""
        return None


def _plain(value: Any) -> Any:
    """A parameter value as plain data (for a specification, YAML or JSON)."""
    if isinstance(value, Component):
        return value.to_spec()
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # a NumPy scalar
        return value.item()
    return value


def stage(kind: str, group: str) -> Callable[[S], S]:
    """Class decorator for a stage base class: give it a registry of the given kind.

    Args:
        kind: The name of the stage in specifications and messages, e.g. ``"filter"``.
        group: The entry-point group of plugins, e.g. ``"dada.filters"``.
    """

    def decorate(cls: S) -> S:
        cls._registry = Registry(kind, cls, group)
        _REGISTRIES[kind] = cls._registry
        return cls

    return decorate


def component(name: str, *, aliases: Sequence[str] = ()) -> Callable[[C], C]:
    """Class decorator: register a concrete component under ``name`` in its stage's registry.

    Put it outermost, above ``@dataclass``. Do not use ``@dataclass(slots=True)``: it replaces the
    class, so the registered one would be stale.
    """

    def decorate(cls: C) -> C:
        registry = getattr(cls, "_registry", None)
        if not isinstance(registry, Registry):
            raise TypeError(f"{cls.__name__} does not derive from a stage marked with @stage")
        registry.add(name, cls, aliases=aliases)
        return cls

    return decorate


# ---------------------------------------------------------------- registries

_REGISTRIES: dict[str, Registry[Any]] = {}


def registries() -> dict[str, Registry[Any]]:
    """Every stage registry, keyed by kind (e.g. ``"filter"``)."""
    return dict(_REGISTRIES)


class Registry(Generic[T]):
    """The components of one stage, built in and from plugins, by name.

    Attributes:
        kind: The stage's name in specifications and messages, e.g. ``"filter"``.
        base: The stage's base class; every component of the stage derives from it.
        group: The entry-point group plugins use, e.g. ``"dada.filters"``.
    """

    def __init__(self, kind: str, base: type[T], group: str) -> None:
        self.kind = kind
        self.base = base
        self.group = group
        self._builtins: dict[str, type[T]] = {}
        self._aliases: dict[str, str] = {}
        self._plugins: dict[str, type[T]] = {}
        self._warned: set[str] = set()  # built-in names checked for a plugin of the same name

    def __repr__(self) -> str:
        return f"Registry({self.kind!r}, {self.base.__name__}, {self.group!r})"

    def add(self, name: str, cls: type[T], *, aliases: Sequence[str] = ()) -> None:
        """Register a built-in component class under ``name`` (and ``aliases``)."""
        if not (isinstance(cls, type) and issubclass(cls, self.base)):
            raise TypeError(f"{cls!r} is not a subclass of {self.base.__name__}")
        for key in (name, *aliases):
            if key in self._builtins or key in self._aliases:
                raise ValueError(f"{self.kind} {key!r} is already registered")
        self._builtins[name] = cls
        for alias in aliases:
            self._aliases[alias] = name

    def builtin_names(self) -> tuple[str, ...]:
        """Names of the built-in components, sorted."""
        return tuple(sorted(self._builtins))

    def plugin_names(self) -> tuple[str, ...]:
        """Names offered by installed plugins (without importing them), excluding built-in names."""
        return tuple(sorted({ep.name for ep in self._entry_points()} - set(self._builtins)))

    def names(self) -> tuple[str, ...]:
        """Every name a specification may use: built-ins, then plugins."""
        return self.builtin_names() + self.plugin_names()

    def get(self, name: str) -> type[T]:
        """The component class registered under ``name``.

        Raises:
            UnknownComponentError: if no built-in or plugin component has this name.
            ConfigError: if two plugins claim the name, or a plugin is not a component of this stage.
        """
        name = self._aliases.get(name, name)
        if name in self._builtins:
            self._warn_if_shadowed(name)
            return self._builtins[name]
        if name in self._plugins:
            return self._plugins[name]
        matches = _distinct([ep for ep in self._entry_points() if ep.name == name])
        if not matches:
            names = self.names()
            close = difflib.get_close_matches(name, names, n=1)
            raise UnknownComponentError(
                [ConfigIssue("", f"unknown {self.kind} {name!r}", names, close[0] if close else None)]
            )
        if len(matches) > 1:
            owners = ", ".join(_distribution(ep) for ep in matches)
            raise ConfigError([ConfigIssue("", f"{self.kind} {name!r} is provided by several plugins: {owners}")])
        (ep,) = matches
        obj = ep.load()
        if not (isinstance(obj, type) and issubclass(obj, self.base)):
            raise ConfigError(
                [
                    ConfigIssue(
                        "",
                        f"plugin {ep.value!r} ({_distribution(ep)}) in group {self.group!r} is not a "
                        f"subclass of {self.base.__name__}",
                    )
                ]
            )
        self._plugins[name] = obj
        return obj

    def name_of(self, cls: type) -> str:
        """The registered name of a component class.

        Raises:
            ValueError: if the class is not registered (e.g. an unregistered subclass).
        """
        for table in (self._builtins, self._plugins):
            for name, registered in table.items():
                if registered is cls:
                    return name
        target = f"{cls.__module__}:{cls.__qualname__}"
        for ep in self._entry_points():  # a plugin class constructed directly, not from a spec
            if ep.value == target and ep.name not in self._builtins:
                self._plugins.setdefault(ep.name, cls)
                return ep.name
        raise ValueError(
            f"{cls.__name__} is not a registered {self.kind}; register it with @component or a "
            f"{self.group!r} entry point"
        )

    def origin(self, name: str) -> str:
        """Where a component comes from: ``"dada"`` or ``"<distribution> <version>"``."""
        name = self._aliases.get(name, name)
        if name in self._builtins:
            return "dada"
        for ep in self._entry_points():
            if ep.name == name:
                return _distribution(ep)
        raise UnknownComponentError([ConfigIssue("", f"unknown {self.kind} {name!r}", self.names())])

    def build(self, spec: Spec, *, path: str = "") -> T:
        """Build a component from its specification (see the module docstring).

        Raises:
            ConfigError: listing every problem found, each with its path.
        """
        issues: list[ConfigIssue] = []
        obj = self._build(spec, path, issues)
        if issues or obj is None:
            raise ConfigError(issues)
        return obj

    def _build(self, spec: Any, path: str, issues: list[ConfigIssue]) -> T | None:
        if isinstance(spec, str):
            name, params = spec, {}
        elif isinstance(spec, Mapping):
            if "type" not in spec:
                issues.append(ConfigIssue(path, f"a {self.kind} needs a 'type'", self.names()))
                return None
            name, params = spec["type"], {k: v for k, v in spec.items() if k != "type"}
        else:
            issues.append(ConfigIssue(path, f"expected a {self.kind} name or a mapping with 'type', got {spec!r}"))
            return None
        try:
            cls = self.get(name)
        except ConfigError as error:
            issues.extend(dataclasses.replace(i, path=_join(path, "type")) for i in error.issues)
            return None

        return _construct(cls, name, params, path, issues)

    def _entry_points(self) -> list[EntryPoint]:
        return list(entry_points(group=self.group))

    def _warn_if_shadowed(self, name: str) -> None:
        # Checked once per name: scanning the installed packages takes milliseconds, and an extractor
        # built in a loop looks its components up every time.
        if name in self._warned:
            return
        self._warned.add(name)
        for ep in self._entry_points():
            if ep.name == name:
                warnings.warn(
                    f"plugin {_distribution(ep)} also provides {self.kind} {name!r}; DADA's built-in one is used",
                    stacklevel=4,
                )
                return


def construct(cls: type[D], params: Mapping[str, Any], *, path: str = "", what: str | None = None) -> D:
    """Build a dataclass (or a plain class with annotated parameters) from a mapping of its parameters.

    The same checks as a component specification, for a structure that is not a registered
    component, such as ``ExtractorConfig``: unknown and missing names, types, ranges and nested
    components.

    Args:
        cls: The class to build.
        params: Its parameters, by name.
        path: The dotted path of the mapping, for messages.
        what: How messages name the class; default its class name.

    Raises:
        ConfigError: listing every problem found.
    """
    if not isinstance(params, Mapping):
        raise ConfigError(
            [ConfigIssue(path, f"expected a mapping of {what or cls.__name__} parameters, got {params!r}")]
        )
    issues: list[ConfigIssue] = []
    obj = _construct(cls, what or cls.__name__, params, path, issues)
    if issues or obj is None:
        raise ConfigError(issues)
    return obj


def _construct(cls: type[D], name: str, params: Mapping[str, Any], path: str, issues: list[ConfigIssue]) -> D | None:
    before = len(issues)
    infos = {p.name: p for p in params_of(cls)}
    for key in params:
        if key not in infos:
            close = difflib.get_close_matches(str(key), list(infos), n=1)
            issues.append(
                ConfigIssue(
                    _join(path, str(key)),
                    f"unknown parameter of {name}",
                    tuple(infos) or ("none",),
                    close[0] if close else None,
                )
            )
    kwargs: dict[str, Any] = {}
    for p in infos.values():
        where = _join(path, p.name)
        if p.name not in params:
            if p.required:
                issues.append(
                    ConfigIssue(
                        where, f"{name} needs this parameter ({p.doc})" if p.doc else f"{name} needs this parameter"
                    )
                )
            continue
        try:
            value = _coerce(params[p.name], p.annotation, where, issues)
        except _InvalidValueError as bad:
            issues.append(ConfigIssue(where, str(bad), bad.allowed))
            continue
        if p.check is not None and (problem := p.check.violation(value)):
            issues.append(ConfigIssue(where, problem))
            continue
        kwargs[p.name] = value
    if len(issues) > before:
        return None
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as error:
        issues.append(ConfigIssue(path, f"{name}: {error}"))
        return None


def fields_spec(obj: Any) -> dict[str, Any]:
    """The parameters of a dataclass instance as plain data (components as their specifications)."""
    return {p.name: _plain(getattr(obj, p.name)) for p in params_of(type(obj))}


class _InvalidValueError(Exception):
    def __init__(self, message: str, allowed: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.allowed = allowed


def _coerce(value: Any, annotation: Any, path: str, issues: list[ConfigIssue]) -> Any:
    """Check ``value`` against a type annotation and convert it (int to float, list to tuple).

    Raises:
        _InvalidValueError: if the value does not fit. A nested component's own problems go to ``issues``.
    """
    origin, args = get_origin(annotation), get_args(annotation)
    if annotation is Any:
        return value
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return _coerce(value, options[0], path, issues)
        for option in options:
            try:
                return _coerce(value, option, path, issues)
            except _InvalidValueError:
                continue
        raise _InvalidValueError(f"{value!r} is none of {', '.join(_type_name(o) for o in options)}")
    if value is None:
        raise _InvalidValueError("must not be null")
    if origin is Literal:
        if value in args:
            return value
        raise _InvalidValueError(f"{value!r} is not allowed", tuple(str(a) for a in args))
    if annotation is bool:
        if isinstance(value, bool):
            return value
        raise _InvalidValueError(f"must be true or false, got {value!r}")
    if annotation is int:
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
        raise _InvalidValueError(f"must be an integer, got {value!r}")
    if annotation is float:
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            return float(value)
        raise _InvalidValueError(f"must be a number, got {value!r}")
    if annotation is str:
        if isinstance(value, str):
            return value
        raise _InvalidValueError(f"must be a string, got {value!r}")
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise _InvalidValueError(f"must be a list, got {value!r}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{path}[{i}]", issues) for i, v in enumerate(value))
        return tuple(value)
    if isinstance(annotation, type) and issubclass(annotation, Component):
        if isinstance(value, annotation):
            return value
        built = annotation._registry._build(value, path, issues)
        if built is not None and not isinstance(built, annotation):
            raise _InvalidValueError(f"must be a {annotation.__name__}")
        return built
    return value


def _type_name(annotation: Any) -> str:
    return getattr(annotation, "__name__", str(annotation))


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _distinct(eps: list[EntryPoint]) -> list[EntryPoint]:
    """Entry points with distinct targets (one distribution found twice on ``sys.path`` counts once)."""
    seen: dict[str, EntryPoint] = {}
    for ep in eps:
        seen.setdefault(ep.value, ep)
    return list(seen.values())


def _distribution(ep: EntryPoint) -> str:
    dist = getattr(ep, "dist", None)
    if dist is None:
        return f"the package providing {ep.value!r}"
    return f"{dist.name} {dist.version}"
