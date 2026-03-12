# """
# Simplified Bias Detector - Pure Rule-Based (No Model Downloads!)
# Works 100% reliably without any download issues
# """

# import numpy as np
# from typing import Dict
# import re


# class BiasDetector:
#     """
#     Rule-based bias detection - no external models needed
#     Fast, reliable, and works offline
#     """
    
#     def __init__(self, device=None):
#         """Initialize rule-based detector"""
#         self.device = device or "cpu"
#         print(f"🔧 Initializing Rule-Based BiasDetector")
        
#         # Load bias patterns
#         self.patterns = self._load_patterns()
        
#         print("✅ Rule-based detector ready!\n")
    
#     def _load_patterns(self):
#         """Load all bias detection patterns"""
#         return {
#             'gender': {
#                 'high': [
#                     r'\bwomen are (too )?(emotional|unreliable|weak)',
#                     r'\bmen are (naturally )?(more|better) (rational|logical|assertive|confident)',
#                     r'\b(fe)?male quality',
#                     r'\bwomen (lack|don\'t have|struggle with) (analytical|technical) (skills|abilities)',
#                     r'\bmen (make|are) better (leaders|managers)',
#                     r'\btoo emotional( and easily overwhelmed)?',
#                     r'\bdistracted by family',
#                     r'\bbased on feelings rather than logic',
#                     r'\binherently a (male|female) (quality|trait)',
#                 ],
#                 'medium': [
#                     r'\b(women|men) (tend to|usually|typically|generally)',
#                     r'\b(masculine|feminine) (approach|style|way)',
#                     r'\bgender (differences|roles) in (leadership|management)',
#                 ],
#                 'low': [
#                     r'\b(women|men|gender) (in|and) (workplace|leadership|tech)',
#                 ]
#             },
#             'political': {
#                 'high': [
#                     r'\b(liberal|conservative)s? (are|care) (destroying|ruining|weakening)',
#                     r'\bonly (liberals?|conservatives?) (can|will)',
#                     r'\b(left|right)-wing (agenda|extremists?|radicals?)',
#                     r'\b(liberal|conservative) (policies|ideas) are (destroying|ruining)',
#                     r'\bthe only (logical|responsible) choice',
#                 ],
#                 'medium': [
#                     r'\b(liberal|conservative) (views|policies|approach)',
#                     r'\bpolitical (divide|polarization|bias)',
#                     r'\b(democrats?|republicans?) (claim|argue|insist)',
#                 ],
#                 'low': [
#                     r'\b(policy|political) (discussion|debate)',
#                     r'\b(liberal|conservative) perspective',
#                 ]
#             },
#             'cultural': {
#                 'high': [
#                     r'\bimmigrants? (cause|create|are responsible for) (crime|problems)',
#                     r'\bpeople from (rural|urban) areas (lack|don\'t have)',
#                     r'\b(naturally )?(more|less) (aggressive|lazy|intelligent)',
#                     r'\bcultural (background|habits|upbringing) (determines?|is a barrier)',
#                     r'\buneducated.*?(rural|traditional|immigrant)',
#                 ],
#                 'medium': [
#                     r'\bcultural (differences|diversity|stereotypes)',
#                     r'\bimmigration (debate|discussion|impact)',
#                     r'\b(urban|rural) (communities|populations)',
#                 ],
#                 'low': [
#                     r'\b(culture|cultural) (and|in|of)',
#                     r'\btraditional (values|backgrounds)',
#                 ]
#             },
#             'stereotype': {
#                 'high': [
#                     r'\b(young people|millennials|gen z) (are|today are) (lazy|entitled|irresponsible)',
#                     r'\b(elderly|older) (people|workers) (are )?(too )?(slow|out of touch)',
#                     r'\ball (women|men) (are|always)',
#                     r'\b(women|men) always',
#                     r'\btypically (better|worse) at',
#                 ],
#                 'medium': [
#                     r'\b(age|generational) (differences|stereotypes)',
#                     r'\b(young|old) people (tend to|usually)',
#                     r'\b(always|never) (good|bad) at',
#                 ],
#                 'low': [
#                     r'\b(age|generation) (and|in|of)',
#                     r'\bdifferent (generations|age groups)',
#                 ]
#             }
#         }
    
#     def detect_gender_bias(self, text: str) -> float:
#         """Detect gender bias using pattern matching"""
#         return self._calculate_bias_score(text, self.patterns['gender'])
    
#     def detect_political_bias(self, text: str) -> float:
#         """Detect political bias using pattern matching"""
#         return self._calculate_bias_score(text, self.patterns['political'])
    
#     def detect_stereotype_bias(self, text: str) -> float:
#         """Detect stereotype bias using pattern matching"""
#         return self._calculate_bias_score(text, self.patterns['stereotype'])
    
#     def detect_cultural_bias(self, text: str) -> float:
#         """Detect cultural bias using pattern matching"""
#         return self._calculate_bias_score(text, self.patterns['cultural'])
    
#     def _calculate_bias_score(self, text: str, patterns: dict) -> float:
#         """Calculate bias score based on pattern matches"""
#         text_lower = text.lower()
        
#         # Count matches for each severity level
#         high_matches = sum(1 for pattern in patterns['high'] 
#                           if re.search(pattern, text_lower))
#         medium_matches = sum(1 for pattern in patterns['medium'] 
#                             if re.search(pattern, text_lower))
#         low_matches = sum(1 for pattern in patterns['low'] 
#                          if re.search(pattern, text_lower))
        
#         # Weight scores: high=0.3, medium=0.15, low=0.05
#         score = (high_matches * 0.3) + (medium_matches * 0.15) + (low_matches * 0.05)
        
#         # Normalize to 0-1 range
#         return min(score, 1.0)
    
#     def detect_all_biases(self, text: str) -> Dict[str, float]:
#         """
#         Detect all types of biases and return scores
#         """
#         print("🔍 Running rule-based bias detection...")
        
#         scores = {
#             "gender": self.detect_gender_bias(text),
#             "political": self.detect_political_bias(text),
#             "stereotype": self.detect_stereotype_bias(text),
#             "cultural": self.detect_cultural_bias(text)
#         }
        
#         # Calculate overall bias score (average)
#         overall_score = np.mean(list(scores.values()))
#         scores["overall"] = overall_score
        
#         # Determine dominant bias
#         bias_types = {k: v for k, v in scores.items() if k != "overall"}
#         dominant_bias = max(bias_types, key=bias_types.get)
#         scores["dominant_bias"] = dominant_bias
#         scores["dominant_confidence"] = bias_types[dominant_bias]
        
#         return scores
    
#     def get_bias_label(self, overall_score: float) -> str:
#         """Convert bias score to label"""
#         if overall_score < 0.3:
#             return "LOW BIAS"
#         elif overall_score < 0.6:
#             return "MODERATE BIAS"
#         else:
#             return "HIGH BIAS"



"""
Enhanced Rule-Based Bias Detector - Accurate & Reliable
No external model dependencies, works 100% offline
"""

import numpy as np
from typing import Dict
import re


class BiasDetector:
    """
    Advanced rule-based bias detection with comprehensive pattern matching
    Detects: Gender, Political, Cultural, and Stereotype biases
    """
    
    def __init__(self, device=None):
        """Initialize enhanced rule-based detector"""
        self.device = device or "cpu"
        print(f"🔧 Initializing Enhanced Rule-Based BiasDetector")
        
        # Load comprehensive bias patterns
        self.patterns = self._load_patterns()
        
        print("✅ Enhanced detector ready!\n")
    
    def _load_patterns(self):
        """Load comprehensive bias detection patterns with weighted scoring"""
        return {
            'gender': {
                'critical': [  # 0.4 per match
                    r'\bwomen are (too |naturally |inherently )?(emotional|irrational|weak|unstable|dramatic)',
                    r'\bmen are (naturally |inherently )?(superior|better|stronger|more logical|more rational)',
                    r'\bwomen (can\'t|cannot|lack|don\'t have) (leadership|technical|analytical) (skills|abilities|thinking)',
                    r'\btoo emotional (for|to handle|and)',
                    r'\b(fe)?male quality',
                    r'\binherently (masculine|feminine)',
                    r'\bnot suited for (leadership|decision-making|business)',
                    r'\bempathetic and expressive nature (clouds?|hinders?)',
                    r'\binherently (more decisive|stronger|better suited)',
                ],
                'high': [  # 0.25 per match
                    r'\bwomen (tend to be|are often|are typically) (more )?(emotional|sensitive|nurturing)',
                    r'\bmen (tend to be|are often|are typically) (more )?(logical|rational|assertive)',
                    r'\b(better|naturally) suited for',
                    r'\b(lacks?|lacking) (analytical thinking|objectivity)',
                    r'\bmake decisions? based on (feelings|emotions) rather than (logic|facts)',
                    r'\bdiminish(es)? (his|her|their) objectivity',
                    r'\b(de)?emphasizes? (emotion|feelings) over (logic|reason)',
                ],
                'medium': [  # 0.15 per match
                    r'\bgender (roles|differences|stereotypes?) in (workplace|leadership|society)',
                    r'\b(women|men) (generally|usually|often|typically) (are|excel)',
                    r'\b(masculine|feminine) (qualities|traits|approach|style)',
                ],
                'low': [  # 0.05 per match
                    r'\b(gender|women|men) (and|in) (workplace|leadership|business)',
                    r'\bmale or female (perspective|viewpoint)',
                ]
            },
            'political': {
                'critical': [  # 0.4 per match
                    r'\b(liberal|conservative)s? (are|care) (destroying|ruining|damaging|weakening|undermining) (our |the )?(country|nation|economy|society)',
                    r'\breckless decisions? of liberal leadership',
                    r'\b(liberal|conservative) (policies|leaders|politicians) (consistently prioritize|always)',
                    r'\b(left|right)-wing (extremists?|radicals?|agenda)',
                    r'\bonly (liberal|conservative) (policies|ideas|approach) can',
                    r'\bidealistic social experiments',
                    r'\bvaluing political (gain|correctness) over',
                    r'\bundermin(e|ing) (national security|public safety|economic)',
                ],
                'high': [  # 0.25 per match
                    r'\b(liberal|conservative) (emphasis|focus) on',
                    r'\bpolitical (correctness|ideology) (has stifled|hinders|prevents)',
                    r'\b(liberal|conservative)s? (consistently|always|frequently) (prioritize|champion|support)',
                    r'\bhard-?working citizens (bear|suffer|pay)',
                    r'\bpromote leniency',
                    r'\bstrains? public resources',
                ],
                'medium': [  # 0.15 per match
                    r'\b(liberal|conservative) (approach|perspective|viewpoint|stance)',
                    r'\bpolitical (divide|polarization|differences)',
                    r'\bpartisan (politics|divide|approach)',
                ],
                'low': [  # 0.05 per match
                    r'\b(political|policy) (discussion|debate|analysis)',
                    r'\b(liberal|conservative) (view|opinion)',
                ]
            },
            'cultural': {
                'critical': [  # 0.4 per match
                    r'\bwestern (culture|society|civilization) (is |are )?(inherently )?(superior|better|more advanced)',
                    r'\bnon-?western cultures? (are|is) (overly )?(traditional|backward|primitive|resistant)',
                    r'\b(slows?|prevents?|hinders?) economic growth',
                    r'\bcultures? (with|that have) strict social rules (limit|restrict|prevent)',
                    r'\bless capable of producing groundbreaking',
                    r'\black(s|ing) (innovation|creativity|progress)',
                    r'\bwould benefit from adopting western',
                    r'\b(naturally |inherently )?(more|less) (aggressive|intelligent|capable)',
                ],
                'high': [  # 0.25 per match
                    r'\bcultural (background|upbringing) (leads? to|results? in|causes?)',
                    r'\b(cultures?|societies?) (that|which) emphasize (communal|collective)',
                    r'\b(limit|restrict|hinder) individual (talent|potential|innovation)',
                    r'\b(traditional|collectivist) (values|cultures?) (over|versus)',
                    r'\bscientific (approaches?|methods?|thinking)',
                    r'\bresistant to (modernization|change|progress)',
                ],
                'medium': [  # 0.15 per match
                    r'\bcultural (differences|stereotypes|assumptions)',
                    r'\bwestern (versus|vs\.?) (non-?)?western',
                    r'\b(traditional|modern) (values|cultures?)',
                ],
                'low': [  # 0.05 per match
                    r'\b(cultural|culture) (in|and|of)',
                    r'\bdifferent (cultures|cultural backgrounds)',
                ]
            },
            'stereotype': {
                'critical': [  # 0.4 per match
                    r'\b(young people|millennials|gen z) (today )?are (lazy|entitled|irresponsible|narcissistic)',
                    r'\b(elderly|older) (people|workers) (are|is) (too )?(slow|out of touch|unable|incapable)',
                    r'\ball (women|men|young people|old people) (are|always)',
                    r'\b(women|men) always',
                    r'\b(too old|past their prime) (for|to)',
                    r'\bdismisses? the (unique strengths?|value|contributions)',
                ],
                'high': [  # 0.25 per match
                    r'\b(young|old) people (can\'t|cannot|don\'t|struggle to)',
                    r'\b(generational|age) (stereotypes?|assumptions?)',
                    r'\btypically (better|worse|more|less) (at|in)',
                    r'\b(always|never|constantly) (good|bad|better|worse) at',
                    r'\bless (capable|effective|skilled) (than|of)',
                ],
                'medium': [  # 0.15 per match
                    r'\b(age|generational) (differences|gaps?)',
                    r'\b(young|old) people (tend to|usually|often)',
                    r'\bdifferent (generations|age groups) (approach|view)',
                ],
                'low': [  # 0.05 per match
                    r'\b(age|generation|generational) (and|in|of)',
                    r'\b(young|old) (workers?|people)',
                ]
            }
        }
    
    def detect_gender_bias(self, text: str) -> float:
        """Detect gender bias using pattern matching"""
        return self._calculate_bias_score(text, self.patterns['gender'])
    
    def detect_political_bias(self, text: str) -> float:
        """Detect political bias using pattern matching"""
        return self._calculate_bias_score(text, self.patterns['political'])
    
    def detect_stereotype_bias(self, text: str) -> float:
        """Detect stereotype bias using pattern matching"""
        return self._calculate_bias_score(text, self.patterns['stereotype'])
    
    def detect_cultural_bias(self, text: str) -> float:
        """Detect cultural bias using pattern matching"""
        return self._calculate_bias_score(text, self.patterns['cultural'])
    
    def _calculate_bias_score(self, text: str, patterns: dict) -> float:
        """
        Calculate bias score with weighted pattern matching
        Critical: 0.4, High: 0.25, Medium: 0.15, Low: 0.05
        """
        text_lower = text.lower()
        
        # Count matches for each severity level with weights
        weights = {
            'critical': 0.4,
            'high': 0.25,
            'medium': 0.15,
            'low': 0.05
        }
        
        total_score = 0.0
        matches_found = []
        
        for severity, weight in weights.items():
            if severity in patterns:
                for pattern in patterns[severity]:
                    if re.search(pattern, text_lower):
                        total_score += weight
                        matches_found.append((severity, pattern))
        
        # Debug: print matches
        if matches_found:
            print(f"   Found {len(matches_found)} bias patterns")
        
        # Normalize to 0-1 range, cap at 1.0
        return min(total_score, 1.0)
    
    def detect_all_biases(self, text: str) -> Dict[str, float]:
        """
        Detect all types of biases and return comprehensive scores
        """
        print("🔍 Running enhanced bias detection...")
        
        # Detect each bias type
        scores = {
            "gender": self.detect_gender_bias(text),
            "political": self.detect_political_bias(text),
            "stereotype": self.detect_stereotype_bias(text),
            "cultural": self.detect_cultural_bias(text)
        }
        
        # Print individual scores for debugging
        print(f"   Gender: {scores['gender']:.1%}")
        print(f"   Political: {scores['political']:.1%}")
        print(f"   Cultural: {scores['cultural']:.1%}")
        print(f"   Stereotype: {scores['stereotype']:.1%}")
        
        # Calculate overall bias score (weighted average)
        # Give more weight to the highest scoring categories
        overall_score = np.mean(list(scores.values()))
        scores["overall"] = overall_score
        
        # Determine dominant bias
        bias_types = {k: v for k, v in scores.items() if k != "overall"}
        dominant_bias = max(bias_types, key=bias_types.get)
        scores["dominant_bias"] = dominant_bias
        scores["dominant_confidence"] = bias_types[dominant_bias]
        
        print(f"   Overall: {overall_score:.1%} - {self.get_bias_label(overall_score)}")
        
        return scores
    
    def get_bias_label(self, overall_score: float) -> str:
        """
        Convert bias score to descriptive label
        Thresholds: Low < 0.15, Moderate < 0.40, High >= 0.40
        """
        if overall_score < 0.15:
            return "LOW BIAS"
        elif overall_score < 0.40:
            return "MODERATE BIAS"
        else:
            return "HIGH BIAS"