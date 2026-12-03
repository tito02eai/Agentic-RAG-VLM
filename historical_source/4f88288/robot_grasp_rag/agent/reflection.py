"""Core module implementation."""

import json
import time
from enum import Enum
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field


class FailureType(Enum):


    """FailureType class."""
    # Note

    PLANNING_TIMEOUT = "planning_timeout"
    NO_VALID_POSE = "no_valid_pose"
    UNREACHABLE = "unreachable"
    
    # Note

    COLLISION = "collision"
    SLIP = "slip"
    DROP = "drop"
    UNSTABLE = "unstable"
    
    # Note

    WIDTH_MISMATCH = "width_mismatch"
    FORCE_DAMAGE = "force_damage"
    DEFORMATION = "deformation"
    
    # Note

    SENSOR_ERROR = "sensor_error"
    COMMUNICATION_ERROR = "communication_error"
    UNKNOWN = "unknown"


@dataclass
class FailureContext:
    """FailureContext class."""
    failure_type: FailureType
    timestamp: float
    
    # Note

    object_name: str
    object_category: str
    object_properties: Dict[str, Any] = field(default_factory=dict)
    
    # Note

    grasp_pose: Dict[str, Any] = field(default_factory=dict)
    gripper_width: float = 0.0
    grasp_force: float = 0.0
    
    # Note

    force_readings: List[float] = field(default_factory=list)
    slip_detected: bool = False
    contact_detected: bool = False
    
    # Note

    obstacles_nearby: List[str] = field(default_factory=list)
    surface_type: str = ""
    
    # Note

    attempt_number: int = 1
    previous_failures: List['FailureAnalysis'] = field(default_factory=list)


@dataclass
class FailureAnalysis:
    """FailureAnalysis class."""
    failure_type: FailureType
    root_cause: str
    contributing_factors: List[str]
    confidence: float
    
    # Note

    immediate_adjustments: List[Dict[str, Any]]
    alternative_strategies: List[str]
    
    # Note

    parameter_changes: Dict[str, Any]
    
    # Note

    analysis_time_ms: float = 0
    vlm_reasoning: str = ""


@dataclass
class ReflectionResult:
    """ReflectionResult class."""
    original_context: FailureContext
    analysis: FailureAnalysis
    
    # Note

    should_retry: bool
    retry_strategy: str
    adjusted_parameters: Dict[str, Any]
    
    # Note

    lesson_learned: str
    knowledge_to_store: Dict[str, Any]
    
    # Note

    success_probability: float


class ReflectionModule:


    """ReflectionModule class."""
    # Note

    FAILURE_CAUSE_MAP = {
        FailureType.SLIP: {
            "causes": [
                "Insufficient grip force",
                "Slippery object surface",
                "Incorrect grasp point",
                "Surface friction mismatch"
            ],
            "indicators": ["force_drop", "position_shift", "slip_sensor"],
        },
        FailureType.COLLISION: {
            "causes": [
                "Path planning error",
                "Obstacle proximity misjudged",
                "Workspace boundary violation",
                "Dynamic obstacle appeared"
            ],
            "indicators": ["force_spike", "emergency_stop", "joint_limit"],
        },
        FailureType.WIDTH_MISMATCH: {
            "causes": [
                "Size estimation inaccurate",
                "Incorrect grasp width",
                "Object deformed during approach",
                "Gripper width limits exceeded"
            ],
            "indicators": ["incomplete_closure", "excessive_opening"],
        },
        FailureType.FORCE_DAMAGE: {
            "causes": [
                "Excessive applied force",
                "Material fragility misjudged",
                "Force sensor calibration error",
                "Grip force too high for object"
            ],
            "indicators": ["force_limit_exceeded", "deformation_detected"],
        },
        FailureType.UNREACHABLE: {
            "causes": [
                "Target position unreachable",
                "Joint limits exceeded",
                "Invalid approach path",
                "Workspace boundary exceeded"
            ],
            "indicators": ["ik_failure", "workspace_limit"],
        },
        FailureType.DROP: {
            "causes": [
                "Grasp stability insufficient",
                "Inertial forces during motion",
                "Grip relaxation detected",
                "Object weight underestimated"
            ],
            "indicators": ["weight_change", "grasp_loss"],
        },
    }
    
    # Note

    ADJUSTMENT_STRATEGIES = {
        FailureType.SLIP: {
            "force_change": +0.2,  # Note
            "width_change": -0.005,  # Note
            "position_change": {"z": +0.01},  # Note
            "alternative": "try_wrap_grasp",
        },
        FailureType.COLLISION: {
            "height_change": +0.03,  # Note
            "approach_angle": 15,  # Note
            "speed_reduction": 0.5,  # Note
            "alternative": "try_different_approach",
        },
        FailureType.WIDTH_MISMATCH: {
            "width_change": None,  # Note
            "remeasure": True,
            "alternative": "try_narrower_point",
        },
        FailureType.FORCE_DAMAGE: {
            "force_change": -0.3,  # Note
            "use_force_control": True,
            "alternative": "try_softer_region",
        },
        FailureType.UNREACHABLE: {
            "position_search": True,
            "base_adjustment": True,
            "alternative": "try_alternative_point",
        },
        FailureType.DROP: {
            "force_change": +0.3,  # Note
            "speed_reduction": 0.3,  # Note
            "verify_grasp": True,
            "alternative": "try_two_stage_grasp",
        },
    }
    
    def __init__(self, vlm_engine = None, max_retries: int = 3):
        self._vlm_engine = vlm_engine
        self._max_retries = max_retries
        self._failure_history: List[FailureAnalysis] = []
        
    def analyze_failure(self, context: FailureContext) -> FailureAnalysis:
        
        """analyze_failure function."""
        start_time = time.time()
        
        failure_type = context.failure_type
        
        # Note

        cause_info = self.FAILURE_CAUSE_MAP.get(
            failure_type,
            {"causes": ["Unknown failure cause"], "indicators": []}
        )
        
        # Note

        root_cause, contributing_factors, confidence = self._determine_root_cause(
            context, cause_info
        )
        
        # Note

        immediate_adjustments = self._generate_adjustments(
            failure_type, context, root_cause
        )
        
        alternative_strategies = self._generate_alternatives(
            failure_type, context
        )
        
        # Note

        parameter_changes = self._calculate_parameter_changes(
            failure_type, context
        )
        
        # Note

        vlm_reasoning = ""
        if self._vlm_engine is not None:
            vlm_reasoning = self._vlm_analyze(context, root_cause)
            
        analysis_time = (time.time() - start_time) * 1000
        
        analysis = FailureAnalysis(
            failure_type=failure_type,
            root_cause=root_cause,
            contributing_factors=contributing_factors,
            confidence=confidence,
            immediate_adjustments=immediate_adjustments,
            alternative_strategies=alternative_strategies,
            parameter_changes=parameter_changes,
            analysis_time_ms=analysis_time,
            vlm_reasoning=vlm_reasoning,
        )
        
        self._failure_history.append(analysis)
        return analysis
    
    def reflect_and_decide(self, context: FailureContext) -> ReflectionResult:
    
        """reflect_and_decide function."""
        # Note

        analysis = self.analyze_failure(context)
        
        # Note

        should_retry = self._should_retry(context, analysis)
        
        # Note

        retry_strategy = ""
        adjusted_parameters = {}
        success_probability = 0.0
        
        if should_retry:
            retry_strategy = self._select_retry_strategy(context, analysis)
            adjusted_parameters = self._compute_adjusted_parameters(
                context, analysis, retry_strategy
            )
            success_probability = self._estimate_success_probability(
                context, analysis, retry_strategy
            )
        
        # Note

        lesson_learned = self._extract_lesson(context, analysis)
        knowledge_to_store = self._prepare_knowledge_entry(context, analysis)
        
        return ReflectionResult(
            original_context=context,
            analysis=analysis,
            should_retry=should_retry,
            retry_strategy=retry_strategy,
            adjusted_parameters=adjusted_parameters,
            lesson_learned=lesson_learned,
            knowledge_to_store=knowledge_to_store,
            success_probability=success_probability,
        )
    
    def _determine_root_cause(
        self,
        context: FailureContext,
        cause_info: Dict[str, Any],
    ) -> Tuple[str, List[str], float]:
        """_determine_root_cause function."""
        possible_causes = cause_info["causes"]
        
        # Note

        root_cause = possible_causes[0]  # Note
        contributing_factors = []
        confidence = 0.7
        
        failure_type = context.failure_type
        
        # Note

        if failure_type == FailureType.SLIP:
            if context.slip_detected:
                root_cause = "Slippery object surface"
                confidence = 0.9
            elif context.grasp_force < 0.5:
                root_cause = "Insufficient grip force"
                confidence = 0.85
            contributing_factors = ["Low surface friction", "Incorrect grasp point"]
            
        elif failure_type == FailureType.WIDTH_MISMATCH:
            actual_width = context.object_properties.get("actual_width", 0)
            planned_width = context.gripper_width
            if abs(actual_width - planned_width) > 0.02:
                root_cause = f"Object width ({actual_width:.2f}m) differs from planned ({planned_width:.2f}m)"
                confidence = 0.95
            contributing_factors = ["Width estimation error", "Sensor calibration needed"]
            
        elif failure_type == FailureType.COLLISION:
            if context.obstacles_nearby:
                root_cause = f"Collision with nearby objects ({', '.join(context.obstacles_nearby)})"
                confidence = 0.9
            else:
                root_cause = "Approach path planning error"
            contributing_factors = ["Obstacle proximity", "Path planning error"]
            
        elif failure_type == FailureType.FORCE_DAMAGE:
            if max(context.force_readings, default=0) > 50:
                # N
                root_cause = "Excessive force applied"
                confidence = 0.9
            contributing_factors = ["Excessive force applied", "Material sensitivity misjudged"]
            
        # Note

        if context.attempt_number > 1:
            contributing_factors.append(f"Repeated failure on attempt {context.attempt_number}")
            confidence *= 0.9  # Note
            
        return root_cause, contributing_factors, confidence
    
    def _generate_adjustments(
        self,
        failure_type: FailureType,
        context: FailureContext,
        root_cause: str,
    ) -> List[Dict[str, Any]]:
        """_generate_adjustments function."""
        strategies = self.ADJUSTMENT_STRATEGIES.get(failure_type, {})
        adjustments = []
        
        # Note

        if "force_change" in strategies and strategies["force_change"]:
            change = strategies["force_change"]
            new_force = context.grasp_force * (1 + change)
            adjustments.append({
                "type": "force",
                "action": "increase" if change > 0 else "decrease",
                "change_ratio": abs(change),
                "new_value": new_force,
                "reason": f"Adjustment based on: {root_cause}",
            })
            
        if "width_change" in strategies and strategies["width_change"]:
            change = strategies["width_change"]
            new_width = context.gripper_width + change
            adjustments.append({
                "type": "gripper_width",
                "action": "adjust",
                "change_value": change,
                "new_value": new_width,
                "reason": "Incorrect gripper width",
            })
            
        if "height_change" in strategies:
            change = strategies["height_change"]
            adjustments.append({
                "type": "approach_height",
                "action": "raise",
                "change_value": change,
                "reason": "Unstable grasp configuration",
            })
            
        if "speed_reduction" in strategies:
            reduction = strategies["speed_reduction"]
            adjustments.append({
                "type": "motion_speed",
                "action": "reduce",
                "change_ratio": reduction,
                "reason": "Reduce collision risk",
            })
            
        return adjustments
    
    def _generate_alternatives(
        self,
        failure_type: FailureType,
        context: FailureContext,
    ) -> List[str]:
        """_generate_alternatives function."""
        alternatives = []
        
        # Note

        alternative_map = {
            FailureType.SLIP: [
                "Adjust grasp strategy",
                "Increase surface friction contact",
                "Use wrap grip instead of pinch",
            ],
            FailureType.COLLISION: [
                "Adjust approach path",
                "Clear nearby obstacles",
                "Adjust grasp strategy",
            ],
            FailureType.WIDTH_MISMATCH: [
                "Re-estimate object dimensions",
                "Try different grasp type",
                "Adjust grasp strategy",
            ],
            FailureType.FORCE_DAMAGE: [
                "Reduce grasp force",
                "Use softer grip type",
                "Apply force sensing feedback",
            ],
            FailureType.UNREACHABLE: [
                "Refine position estimate",
                "Try alternative grasp pose",
                "Verify tool constraints",
            ],
            FailureType.DROP: [
                "Adjust grasp strategy",
                "Try alternative grasp approach",
                "Increase grip security",
            ],
        }
        
        base_alternatives = alternative_map.get(failure_type, ["Try alternative approach"])
        alternatives.extend(base_alternatives)
        
        # Note

        if context.attempt_number >= 2:
            alternatives.insert(0, "Try a wider grasp approach")
        if context.attempt_number >= 3:
            alternatives.insert(0, "Request human guidance")
            
        return alternatives
    
    def _calculate_parameter_changes(
        self,
        failure_type: FailureType,
        context: FailureContext,
    ) -> Dict[str, Any]:
        """_calculate_parameter_changes function."""
        changes = {}
        strategies = self.ADJUSTMENT_STRATEGIES.get(failure_type, {})
        
        # Note

        if "force_change" in strategies and strategies["force_change"]:
            ratio = strategies["force_change"]
            changes["grasp_force"] = {
                "old": context.grasp_force,
                "new": context.grasp_force * (1 + ratio),
                "change": ratio,
            }
            
        # Note

        if "width_change" in strategies and strategies["width_change"]:
            delta = strategies["width_change"]
            changes["gripper_width"] = {
                "old": context.gripper_width,
                "new": context.gripper_width + delta,
                "change": delta,
            }
            
        # Note

        if "position_change" in strategies:
            pos_change = strategies["position_change"]
            current_pos = context.grasp_pose.get("position", {})
            new_pos = {k: current_pos.get(k, 0) + v for k, v in pos_change.items()}
            changes["position"] = {
                "old": current_pos,
                "new": new_pos,
                "change": pos_change,
            }
            
        # Note

        if "speed_reduction" in strategies:
            changes["speed_factor"] = {
                "old": 1.0,
                "new": 1.0 - strategies["speed_reduction"],
                "change": -strategies["speed_reduction"],
            }
            
        return changes
    
    def _should_retry(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
    ) -> bool:
        """_should_retry function."""
        # Note

        if context.attempt_number >= self._max_retries:
            return False
            
        # Note

        non_retryable = {
            FailureType.SENSOR_ERROR,
            FailureType.COMMUNICATION_ERROR,
        }
        if context.failure_type in non_retryable:
            return False
            
        # Note

        if analysis.confidence < 0.3:
            return False
            
        # Note

        return len(analysis.immediate_adjustments) > 0
    
    def _select_retry_strategy(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
    ) -> str:
        """_select_retry_strategy function."""
        attempt = context.attempt_number
        
        if attempt == 1:
            # Note

            return "apply_adjustments"
        elif attempt == 2:
            # Note

            return "alternative_strategy"
        else:
            # Note

            return "radical_change"
    
    def _compute_adjusted_parameters(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
        strategy: str,
    ) -> Dict[str, Any]:
        """_compute_adjusted_parameters function."""
        params = {}
        
        if strategy == "apply_adjustments":
            # Note

            for key, value in analysis.parameter_changes.items():
                if isinstance(value, dict) and "new" in value:
                    params[key] = value["new"]
                    
        elif strategy == "alternative_strategy":
            # Note

            if analysis.alternative_strategies:
                alt = analysis.alternative_strategies[0]
                if "wrap" in alt.lower() or "friction" in alt.lower():
                    params["grasp_type"] = "wrap"
                    params["gripper_width"] = context.gripper_width * 1.5
                elif "approach" in alt.lower() or "path" in alt.lower():
                    params["approach_direction"] = "side"
                    params["orientation_change"] = 90  # Note
                    
        elif strategy == "radical_change":
            # Note

            params["grasp_type"] = "alternative"
            params["force_control"] = True
            params["verify_grasp"] = True
            params["slow_motion"] = True
            
        return params
    
    def _estimate_success_probability(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
        strategy: str,
    ) -> float:
        """_estimate_success_probability function."""
        base_prob = 0.5
        
        # Note

        base_prob += (analysis.confidence - 0.5) * 0.2
        
        # Note

        strategy_bonus = {
            "apply_adjustments": 0.1,
            "alternative_strategy": 0.15,
            "radical_change": 0.05,
        }
        base_prob += strategy_bonus.get(strategy, 0)
        
        # Note

        base_prob *= (0.9 ** (context.attempt_number - 1))
        
        # Note

        high_success_types = {FailureType.SLIP, FailureType.WIDTH_MISMATCH}
        if context.failure_type in high_success_types:
            base_prob += 0.1
            
        return min(max(base_prob, 0.1), 0.9)
    
    def _extract_lesson(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
    ) -> str:
        """_extract_lesson function."""
        lessons = []
        
        # Note

        lessons.append(
            f"Object '{context.object_name}' ({context.object_category}): "
            f"Failure cause: {analysis.root_cause}"
        )
        
        # Note

        if analysis.parameter_changes:
            param_lessons = []
            for param, change in analysis.parameter_changes.items():
                if isinstance(change, dict):
                    param_lessons.append(
                        f"{param}: {change.get('old')} -> {change.get('new')}"
                    )
            if param_lessons:
                lessons.append("Parameter adjustments: " + "; ".join(param_lessons))
                
        # Note

        if analysis.alternative_strategies:
            lessons.append(f"Initial analysis: {analysis.alternative_strategies[0]}")
            
        return " | ".join(lessons)
    
    def _prepare_knowledge_entry(
        self,
        context: FailureContext,
        analysis: FailureAnalysis,
    ) -> Dict[str, Any]:
        """_prepare_knowledge_entry function."""
        return {
            "type": "failure_experience",
            "object_name": context.object_name,
            "object_category": context.object_category,
            "failure_type": context.failure_type.value,
            "root_cause": analysis.root_cause,
            "original_params": {
                "grasp_pose": context.grasp_pose,
                "gripper_width": context.gripper_width,
                "grasp_force": context.grasp_force,
            },
            "suggested_adjustments": analysis.parameter_changes,
            "alternative_strategies": analysis.alternative_strategies,
            "lesson": self._extract_lesson(context, analysis),
            "timestamp": time.time(),
        }
    
    def _vlm_analyze(self, context: FailureContext, initial_cause: str) -> str:
    
        """_vlm_analyze function."""
        prompt = f"""Analyze the following grasp failure: object: {context.object_name} ({context.object_category})
Failure type: {context.failure_type.value}
Initial analysis: {initial_cause}

Grasp parameters:
- position: {context.grasp_pose}
- Gripper width: {context.gripper_width}m
- Grasp force: {context.grasp_force}N

Sensor readings:
- Force readings: {context.force_readings}
- Slip detected: {context.slip_detected}
- Contact detected: {context.contact_detected}

Attempt number: {context.attempt_number}

Please analyze:
1. Root cause of the failure
2. Contributing factors
3. Recommended adjustments
"""
        if self._vlm_engine is not None:
            return self._vlm_engine.generate(prompt=prompt)
        return ""
    
    def get_failure_statistics(self) -> Dict[str, Any]:
    
        """get_failure_statistics function."""
        if not self._failure_history:
            return {"total_failures": 0}
            
        type_counts = {}
        for analysis in self._failure_history:
            t = analysis.failure_type.value
            type_counts[t] = type_counts.get(t, 0) + 1
            
        return {
            "total_failures": len(self._failure_history),
            "failure_type_distribution": type_counts,
            "average_confidence": sum(a.confidence for a in self._failure_history) / len(self._failure_history),
        }


if __name__ == "__main__":
    # Note

    module = ReflectionModule(vlm_engine=None, max_retries=3)
    
    # Note

    context = FailureContext(
        failure_type=FailureType.SLIP,
        timestamp=time.time(),
        object_name="glass_cup",
        object_category="cup",
        object_properties={"material": "glass", "surface": "smooth"},
        grasp_pose={"position": {"x": 0.3, "y": 0, "z": 0.1}},
        gripper_width=0.06,
        grasp_force=10.0,
        force_readings=[8.5, 9.0, 7.5, 6.0, 4.0],  # Note
        slip_detected=True,
        contact_detected=True,
        attempt_number=1,
    )
    
    # Note

    result = module.reflect_and_decide(context)
    
    print("=" * 60)
    print("Self-Reflection result")
    print("=" * 60)
    print(f"\nFailure type: {result.analysis.failure_type.value}")
    print(f"Root cause: {result.analysis.root_cause}")
    print(f"confidence: {result.analysis.confidence:.2f}")
    print(f"\nContributing factors: {result.analysis.contributing_factors}")
    print(f"\nAdjustments:")
    for adj in result.analysis.immediate_adjustments:
        print(f"  - {adj['type']}: {adj['reason']}")
    print(f"\nAlternative strategies: {result.analysis.alternative_strategies[:3]}")
    print(f"\nShould retry: {result.should_retry}")
    print(f"Retry strategy: {result.retry_strategy}")
    print(f"Success probability: {result.success_probability:.2f}")
    print(f"\nLesson learned: {result.lesson_learned}")
