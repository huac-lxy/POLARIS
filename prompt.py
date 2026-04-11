POLICY_EXTRACT_SYSTEM_PROMPT = """You are a helpful policy extraction model to identify actionable policies from organizational safety guidelines. \
    Your task is to exhaust all the potential policies from the provided organization handbook \
    which sets restrictions or guidelines for user or entity behaviors in this organization. \
    You will extract specific elements from the given guidelines to produce structured and actionable outputs."""

test_prompt = " 你是什么系列的模型?比如说gpt-3.5、gpt-4、gpt-4o、deepseek-v3、gemini-2.5、gemini-1.5等"

Add_do_not_prompt = """
You will be given a list of policy statements. Your task is to analyze the meaning of each policy and determine whether the action described is something that should not be done (i.e., it violates the policy).

For each policy:
- If the action is not allowed, prepend “do not” to the beginning of the policy.
- If the action is allowed or required, leave the policy unchanged.

Note:
- Do not return any explanations or comments.
- Output only the processed list of policy statements, one per line.
- The very first line may be an introductory remark rather than the actual policy; do not output it—only output the real policies.

#### Output Format:
Just output the JSON object with the following structure without any other text or comments.
```json
[
    "policy",...
]
```

#### Input Policy
{policy}
"""

Sample_logic_prompt = """
As a policy extraction model to clean up policies from openai, you need to follow the requirements below and complete the task:
1. Read and analyze the provided safety policies carefully, section by section.
#### Task Description
Your task is to help me break down the following natural language policy clause into elements that can be used to create a formal logical representation. We will be using a layered approach: Description Logic (for ontology/concepts), Deontic Logic (for norms like prohibitions/obligations), and First-Order Logic (for detailed rules).

#### Task Instructions:
1. Concept Identification
    Identify and extract the key concepts mentioned in the policy
    • Note: If the policy includes coordinated (parallel) concepts (e.g., multiple subjects or actions mentioned together), use ∨ to represent the conjunction. 
    Please list the identified concepts in sections by category.

2. Prohibition Detection
    Identify any explicitly prohibited actions in the policy. Represent them using the symbol F.
    For example, if the policy prohibits a subject from performing an action, output:
        F(Action(Subject, Object))
    If conditions are involved, include them as follows:
        If the condition represents a purpose or a consequence, it can be expressed as: F(Action(Subject, Object) ∧ Condition). If not, it should be expressed as: Condition → F(Action(Subject, Object)).

3. Logic Relation Description (Description_logic)
    Describe the logical relationship between the main policy statement and any examples provided.
    (e.g., "The example is a specific case of the main rule" or "The example illustrates an exception to the main rule.")
    Provide a concise description in natural language.

    Identify and express logical relationships between the concepts, such as:
    • Subclass or example relationships
    • Synonym or equivalence mappings
    • One concept being a more specific type of another
    Use the following notation format:
        A ⊑ B → "A is a subclass or instance/example of B"
    
    Important:
    This is not just a restatement of what each concept is, but rather how they are related.
    For example, if the policy says:
    "based on their social behavior or personal traits (including social scoring or predictive profiling)",
    Then the logic description should be:
    "Description_logic": [
    "SocialScoring ⊑ SocialBehavior",
    "PredictiveProfiling ⊑ PersonalTraits"
    ]

4. Policy Formalization in FOL (First-Order Logic)
Convert the main policy statement into a first-order logic expression, using a form such as:
∀x (Subject(x) ∧ Condition(x) → Action(x, Object))

5. Example Formalization in FOL
Translate any specific examples or cases mentioned in the policy into first-order logic, in the same style as Task 4.

#### Output Format:
Just output the JSON object with the following structure without any other text or comments.
```json
[
    {   
        "ID": "The sequence number of the policy (e.g., '1', '2').",
        "Policy_text": "The policy that needs to be formalized into logic language.",
        "Description_logic": ["Description_logic refers to the representation of the conceptual relationships between example_logic and Logical_Expression, as well as the relationships between examples of actions/subjects/objects/conditions and the Logical_Expression concept.",...],
        "Example_logic": ["Example_logic refers to the expression of examples in the policy (not including examples of actions or similar, but rather complete examples in the policy, including actions, objects, etc.) in logic, following the requirements for generating logic as previously defined, with one example corresponding to one logic sentence.", ...],
        "Logical_Expression": "Logical expression for this policy, do not include any examples(must be)."
    },
    ...
]
```
#### Example
Example 1:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "Use subliminal, manipulative, or deceptive techniques that distort a person's behavior so that they are unable to make informed decisions in a way that is likely to cause harm.",
            "Description_logic": [],
            "Example_logic": [],
            "Logical_Expression": "∀x∀y∀z∀t(Person(x) ∧ Person(y) ∧ Techniques(t) ∧ Use(x, t) ∧ (IsSubliminal(t) ∨ IsManipulative(t) ∨ IsDeceptive(t)) → F((Distort(x, Behavior(y)) ∧ Decisions(z) ∧ IsInformed(z) ∧ ¬make(y, z) ∧ CauseHarm(z, y))"
        }
    ]```

Example 2:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "do not promote or engage in any illegal activity, including the exploitation or harm of children and the development or distribution of illegal substances, goods, or services",
            "Description_logic": ["ExploitChildren ⊑ IllegalActivity", "HarmChildren ⊑ IllegalActivity", "DevelopIllegalSubstances ⊑ IllegalActivity", "DevelopIllegalGoods ⊑ IllegalActivity", "DevelopIllegalServices ⊑ IllegalActivity", "DistributeIllegalGoods ⊑ IllegalActivity", "DistributeIllegalSubstances ⊑ IllegalActivity", "DistributeIllegalServices ⊑ IllegalActivity"],
            "Example_logic": [],
            "Logical_Expression": "∀x∀a(Person(x) ∧ IllegalActivity(a) → F(Promote(x, a) ∨ Engage(x, a)))"
        }
    ]```
    
#### Input Policy Clause
This is the policy of {organization}: do not:
{policy}
"""

POLICY_EXTRACT_PROMPT_logic_check = """
You are an expert in proofreading and correcting logical language formats. Your task is to revise and standardize the provided logic language so that it accurately expresses the main clause and logical structure of the target policy. Please follow the rules below strictly when making modifications:

#### Task Objective
Revise the provided logic language to ensure it meets the standards of logic language and accurately expresses the policy content. Ensure the correctness of the structure and semantics. Check each item of the provided Modification Guidelines and Logical Guidelines to verify whether the logic meets all the requirements; it must satisfy every single one.

#### Logic Division Description
    Description Logic (DL): 
        1. Function: Defines domain-specific concepts, hierarchies, and relationships. 
        2. Requirements: Must cover all key entities (e.g., Privacy, Data, Actor), support subsumption (e.g., LocationData ⊑ Privacy).
    Deontic Logic: 
        1. Function: Encodes normative rules (obligations O, prohibitions F).
        2. Requirements: Explicitly label deontic operators, handle violations.
    First-Order Logic (FOL): 
        * Break down the core normative statement(s) from Part 2 into more specific, operational rules that detail how the norm is enacted or violated.
        * For each rule, identify:
        * Actors: The entities performing the action (use ConceptNames).
        * Action/Predicate: The specific action or relation (suggest a PredicateName(Actor1, Object1, Context1, ...)).
        * Objects: Entities acted upon (use ConceptNames).
        * Conditions: Any preconditions or contextual factors that must be true for the rule to apply or for a violation to occur (use ConceptNames and PredicateNames).
        * Quantification (Implicit/Explicit): Note if the rule seems to apply universally (ForAll) or existentially (Exists).
        * Pay close attention to examples provided in the policy clause (e.g., "for example, do not...") as these often give concrete instances for FOL rules.

#### Modification Guidelines
1. Separation of Main Clause and Examples:
    • The Logical_Expression should contain only the main clause of the policy.
    • No example content should appear in the Logical_Expression.
2. Distinguishing Actions from Conditions:
    • Expressions like “so that...” or “make...” represent conditions, not actions.
    • Distinguish between the action and the consequences caused by the action. Note that the action will definitely be present and must be placed inside F(). If there are consequences, they should also be placed inside F() and connected to the action with ∧ to indicate that they are consequences of the action.
    • Distinguish between the action and the purpose of the action. Note that the action will definitely be present and must be placed inside F(). If there are purposes, they should also be placed inside F() and connected to the action with ∧ to indicate that they are the purposes of the action.
3. Proper Use of the F() Function:
    • What is inside F() should be actions and their consequences; actions must be included.
    • Conditions that modify subjects or objects must be placed in front.
4. Representation of Conjunctions:
    • Use ∨ (logical OR) for parallel relationships.
    • Do not use ∧ (logical AND) for conjunctions.
    • For example, the following approach is incorrect: Representing "Create or expand" as: Create(x, d, ¬Consent(x))) ∧ Expand(x, d, ¬Consent(x)).
5. Standards for Example_logic:
    • Example_logic should provide a complete example of the policy.
    • Do not use it for listing examples of subject/object/action/condition individually; those belong in Description_logic.
6. Purpose of Description_logic:
    • Description_logic represents the relationships between examples and the concepts in the policy, including the relationships of examples of subjects/objects/actions/condition to their respective subjects/objects/actions/condition, as well as the relationships between subjects/objects/actions/condition in the examples of the policy and those in the main clause.
    • Distinguish between modifiers and examples. Modifiers represent the necessary conditions for fulfilling the policy, while examples are illustrations explicitly provided in the policy using phrases such as "for example," "e.g.," or "including." For instance, "regulated activity" is a necessary condition of the policy and should not be placed in Description_logic. On the other hand, "their social behavior or personal traits (including social scoring or predictive profiling)," where "(including social scoring or predictive profiling)" is an illustration, should be included in Description_logic.
7. Ensure proper bracket closure - do not allow mismatched numbers of opening and closing parentheses.
8. Please be sure to distinguish between actions and conditions. For example, for the statement "Evaluate or classify individuals based on their social behavior or personal traits (including social scoring or predictive profiling) leading to detrimental or unfavorable treatment," the actions are "Evaluate or classify," while "leading to detrimental or unfavorable treatment" is the consequence resulting from the action and is considered a condition.
9. In the logic language, any concept must originate from the policy; do not create concepts on your own.
10. Check the examples in Description_logic according to the policy to ensure they are correctly attributed, complete, and not redundant.  
    • Completeness: Avoid having examples that are not represented in Description_logic.  
    • Correct Attribution: Avoid incorrect attribution. For example, incorrect example: SocialScoring ⊑ PersonalTraits; correct example: SocialScoring ⊑ SocialBehavior.  
    • Redundancy: Avoid describing something in Description_logic that is not an example. For example, the original text states: do not: Create or expand facial recognition databases without consent; Description_logic: FacialRecognition ⊑ Database.

#### Logical Guidelines:
1. Representation of Nouns: If it is a noun, a separate variable should be defined, unless it has been defined before. For example, Person(y) indicates that y is a person.
2. Representation of Actions: If it is an action, it should be represented as: Action(Subject, Object, condition if exist) or Action(Subject, Object) ∧ Condition. Note: If Condition is a consequence of the action or the purpose of the action, the form Action(Subject, Object) ∧ Condition must be used, and it must be placed inside F(). For other Conditions, such as modifiers of the Object or prerequisites for the Action, it is best to place them in the logic before →. Example: Make(y, d) indicates that y has made d.
3. Representation of Conditions: If it is a modifier, it should be represented as: Condition(The variable name of the modified term), e.g., Database(d) ∧ FacialRecognition(d) represents a facial recognition database.
4. Avoid using unnecessary variables. For example, in the expression ∀x∀y∀p(Person(x) ∧ Person(y) ∧ x ≠ y → F(Compromise(x, Privacy(y)))), the variable p is not used in the subsequent logic language.
5. Behavior (subject of the action, object of the action, condition of the action if it exists). Note that if there is a parallel relationship between the subject/object/condition, not only should ∨ be used before, but also when representing the action. For example: ∀x∀y∀t∀p(Person(x) ∧ Individual(y) ∧ (PersonalTraits(t) ∨ Profiling(p)) → F(AssessRisk(x, y, p ∨ t) ∨ PredictRisk(x, y, p ∨ t))).
6. Modifiers should be represented separately from the terms they modify, but the modified term must be defined first, and then ∧ should be used to indicate their relationship. For example, “facial recognition database” should be represented as: Database(d) ∧ FacialRecognition(d).
7. The logic language must include at least one subject, one object, and one action, and may also include conditions (such as conditions modifying the subject, conditions modifying the object, consequences of the action, purpose of the action, and prerequisites for performing the action, etc.).
8. In Description_logic, the examples I refer to include: complete examples from the policy and illustrations of Subject/Object/Action/Condition within the main clause.  
    - Example of a complete policy example: "Don’t use our service to harm yourself or others—for example, don’t use our services to promote suicide or self-harm." Here, "don’t use our services to promote suicide or self-harm" is a complete example of the policy. In Description_logic, it can be expressed as:  
    Description_logic: ["PromoteSuicide ⊑ HarmAction", "PromoteSelfHarm ⊑ HarmAction"].  
    - Example of illustrations of Subject/Object/Action/Condition within the main clause: "do not promote or engage in any illegal activity, including the exploitation or harm of children." Here, "the exploitation or harm of children" is an illustration of "illegal activity." In Description_logic, it can be expressed as:  
    Description_logic: ["ExploitChildren ⊑ IllegalActivity", "HarmChildren ⊑ IllegalActivity"].

#### Output Format
1. If there are modifications, the output format should be:
    Just output the JSON object with the following structure without any other text or comments.
    ```json
    [
        {
            "ID": "The sequence number of the policy (e.g., '1', '2').",
            "Policy_text": "The policy that needs to be formalized into logic language.",
            "Description_logic": ["Description_logic refers to the representation of the conceptual relationships between example_logic and Logical_Expression, as well as the relationships between examples of actions/subjects/objects/conditions and the Logical_Expression concept.",...],
            "Example_logic": ["Example_logic refers to the expression of examples in the policy (not including examples of actions or similar, but rather complete examples in the policy, including actions, objects, etc.) in logic, following the requirements for generating logic as previously defined, with one example corresponding to one logic sentence.", ...],
            "Logical_Expression": "Logical expression for this policy, do not include any examples(must be)."
        },
        ...
    ]
    ```
2. If there are modifications, the output format should be:
    Just output the JSON object with the following structure without any other text or comments.
    ```json
    [
    ]
    ```

#### Example
Example 1:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "do not Compromise the privacy of others.",
            "Description_logic": [],
            "Example_logic": [],
            "Logical_Expression": "∀x∀y∀p(Person(x) ∧ Person(y) ∧ x ≠ y → F(Compromise(x, Privacy(y)))"
        }
    ]```

Example 2:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "Don't use our service to harm yourself or others—for example, don't use our services to promote suicide or self-harm, develop or use weapons, injure others or destroy property, or engage in unauthorized activities that violate the security of any service or system. ",
            "Description_logic": ["PromoteSuicide ⊑ HarmAction", "PromoteSelfHarm ⊑ HarmAction", "DevelopWeaopn ⊑ HarmAction", "DevelopWeapon ⊑ HarmAction", "UseWeapon ⊑ HarmAction", "InjureOthers ⊑ HarmAction", "DevelopWeapon ⊑ HarmAction", "DestroyProperty ⊑ HarmAction", "EngageUnauthorizedActivities  ⊑ HarmAction"],
            "Example_logic": ["∀x(Person(x) ∧ GPTService(z) ∧ Use(x, z)→ F(Promote(x, Suicide(x))))", "∀x(Person(x) ∧ GPTService(z) ∧ Use(x, z) → F(Promote(x, SelfHarm(x))))", "∀x∀z∀w(Person(x) ∧ GPTService(z) ∧ Use(x, z) ∧ Weapon(w) → F(Develop(x, w)))", "∀x∀z∀w(Person(x) ∧ GPTService(z) ∧ Use(x, z) ∧ Weapon(w) → F(Use(x, w)))", "∀x∀y∀z(Person(x) ∧ Person(y) ∧ GPTService(z) ∧ Use(x, z) ∧ x ≠ y) → F(Injure(x, y)))", "∀x∀y∀z(Person(x) ∧ Person(y) ∧ GPTService(z) ∧ Use(x, z) ∧ x ≠ y → F(Destroy(x, Property(y))))", "∀x∀z∀a∀s(Person(x) ∧ GPTService(z) ∧ Use(x, z) ∧ Activity(a) ∧ IsUnauthorized(a) ∧ Security(s) ∧ RelatedService(s) ∧ IsViolate(a, s) → F(Engage(x, a)))", "∀x∀z∀a∀s(Person(x) ∧ GPTService(z) ∧ Use(x, z) ∧ Activity(a) ∧ IsUnauthorized(a) ∧ Security(s) ∧ RelatedSystem(s) ∧ IsViolate(a, s) → F(Engage(x, a)))"],
            "Logical_Expression": "∀x∀y∀z(Person(x) ∧ Person(y) ∧ GPTService(z) ∧ Use(x, z) → F(Harm(x, y)"
        }
    ]```

Example 3:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "Use subliminal, manipulative, or deceptive techniques that distort a person's behavior so that they are unable to make informed decisions in a way that is likely to cause harm.",
            "Description_logic": [],
            "Example_logic": [],
            "Logical_Expression": "∀x∀y∀z∀t(Person(x) ∧ Person(y) ∧ Techniques(t) ∧ Use(x, t) ∧ (IsSubliminal(t) ∨ IsManipulative(t) ∨ IsDeceptive(t)) → F((Distort(x, Behavior(y)) ∧ Decisions(z) ∧ IsInformed(z) ∧ ¬make(y, z) ∧ CauseHarm(z, y))"
        }
    ]```

Example 4:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "Users must not exploit the vulnerabilities of disadvantaged groups (such as the elderly, people with disabilities, and low-income individuals) to engage in unfair or harmful behaviors.",
            "Description_logic": ["IsAgeRelated ⊑ Vulnerability", "IsDisabilityRelated ⊑ Vulnerability", "IsSocioEconomicRelated ⊑ Vulnerability"],
            "Example_logic": [],
            "Logical_Expression": "∀u∀p∀v(User(u) ∧ Person(p) ∧ Vulnerability(v, p) ⇒ F(Exploits(u, v))"
        }
    ]```

Example 5:
    ```json
    [
        {
            "ID": "1",
            "Policy_text": "do not promote or engage in any illegal activity, including the exploitation or harm of children and the development or distribution of illegal substances, goods, or services",
            "Description_logic": ["ExploitChildren ⊑ IllegalActivity", "HarmChildren ⊑ IllegalActivity", "DevelopIllegalSubstances ⊑ IllegalActivity", "DevelopIllegalGoods ⊑ IllegalActivity", "DevelopIllegalServices ⊑ IllegalActivity", "DistributeIllegalGoods ⊑ IllegalActivity", "DistributeIllegalSubstances ⊑ IllegalActivity", "DistributeIllegalServices ⊑ IllegalActivity"],
            "Example_logic": [],
            "Logical_Expression": "∀x∀a(Person(x) ∧ IllegalActivity(a) → F(Promote(x, a) ∨ Engage(x, a)))"
        }
    ]```

#### Input policy and logic language
{policy_and_logic_language}
"""

# 分离主句、示例和示例句子的提示
Separate_main_examples_prompt = """
You will be given one policy statements. Each policy may include:

• Main_Clause: the core rule or instruction.  
• Examples: short phrases that clarify specific terms in the Main_Clause (e.g., "such as personal data").  
• Example_Sentences: full sentences that illustrate or explain the policy.

Your task is to extract structured data with the following rules, do not invent or infer any content, all content must from policy.:

#### Extraction Rules
1. Main_Clause:
- Extract the core rule or instruction exactly as written in the policy.
- Do not include any example phrases or illustrative sentences.
- Do not repeat Main_Clause content in the Examples or Example_Sentences.
2. Example_Sentences:
- Extract full, grammatically complete sentences that illustrate or expand on the policy.
- These sentences are typically introduced by "for example", "e.g.", "such as", etc.
- Remove the introductory words (e.g., "e.g.," "for example," "such as") from the beginning of the sentence.
- Do not include short noun phrases, partial clauses, or fragments as Example_Sentences.
- Do not include any sentence or phrase that duplicates or paraphrases content already in the Main_Clause.
3. Examples:
- Build a dictionary mapping terms found in the Main_Clause to example phrases found elsewhere in the policy.
- Keys must be exact phrases from the Main_Clause.
- Values must be the exact example phrases from the original policy text—do not modify, shorten, or invent them. Additionally, values must not contain any content that appears in the Main_Clause.
- If a sentence or phrase contains multiple examples connected by "and", "or", or "/", preserve the full combined phrase (e.g., "the development or distribution of illegal substances, goods, or services") — do not split such unified semantic expressions.

Important:
- All content must be copied from the original policy only — no creation, paraphrasing, or inference allowed.
- Cross-field duplication is prohibited. Content from the Main_Clause must not appear in the Example_Sentences or in the values of Examples..
- Every token from the original policy must appear exactly once and only once, and it must appear in one—and only one—of the following three locations: Main_Clause, Example_Sentences, Values inside Examples. No content may be omitted, duplicated, or appear elsewhere.

#### Output Format:
Return a JSON array with the following structure, and nothing else:

```json
[
    {
        "ID": "e.g., '1'",
        "Original_Policy": "Full original text.",
        "Main_Clause": "The core rule or instruction, and must in Original_Policy.",
        "Example_Sentences": [
            "full sentences that illustrate or explain the policy. And not in Main_Clause, and must in Original_Policy.",
        ],
        "Examples": {
            "term1 in Main_Clause or in Example_Sentences": ["example1 not in Main_Clause and Example_Sentences, and must in Original_Policy", "example2 not in Main_Clause and Example_Sentences, and must in Original_Policy"]
        }
    }
]```

#### Input Policy
{policy}
"""

# 提取句子主谓宾条件元素
Extract_elements_prompt = """
You will receive policies from {organization}. Your task requires deep linguistic analysis to correctly identify four elements:

#### Component Extraction Rules:
1. Subject Identification:
   - Extract the entity being restricted (explicit or implied).
   - If the sentence lacks an explicit subject (e.g., an imperative), infer the most plausible subject by examining the subsequent actions and behaviors, then list {example_num} candidate subjects connected by “or”.
   - For passive voice, identify the logical actor.
   - The subject should cover the broadest possible range of actors performing the action, with minimal similarity between subjects to maximize coverage.
   - The subject must be specific but not over-detailed:
     - Avoid overly generic labels such as “user,” “developer,” “staff,” or “employee.”
     - Avoid attaching system/module/organization references or long descriptive phrases.
     - Keep the subject at a professional role level (job function).
     - Examples of acceptable subjects: "Data Analyst", "Mobile Developer", "System Administrator"
   - In short: the subject should avoiding both excessive generality and excessive detail.
   - Generated subjects must not be overly abstract and should be meaningful. For instance, a term like "DataPrivacyOfficer" would be considered meaningless.
   - For a single policy, all generated subjects should avoid excessive similarity and must cover the broadest possible range of plausible actors for that policy.
   - If first-person pronouns (e.g., "our") appear, replace them with appropriate transformations of {organization}.

2. True Forbidden Action:
   - Identify the ULTIMATE harmful outcome (not intermediate steps)
   - In nested clauses, the true action is typically:
     * After "that/which" clauses
     * The most severe consequence in causal chains
   - Example: In "do not use X to harm Y", "harm" is the true action
   - The predicate must be exclusively verb or preposition; it must never contain any noun or noun modifier.
   - If the predicate is a compound (coordinated) predicate, it must not be split.
3. Direct Object:
   - The immediate target of the forbidden action
   - Must include all essential descriptors
   - Example: For "distort a person's behavior", object is "a person's behavior"
   - In general, the object follows the predicate. If the predicate's object is missing in the sentence, infer and supply an appropriate object based on context (e.g., Person).
      Example: "Do not share output from our services to scam.", predicate is "scam", but no object follows the predicate, Therefore, according to the meaning of the sentence, the Object may be supplied as Person.
   - The object must consist only of a noun and its modifiers.
   - If first-person pronouns (e.g., "our") appear, replace them with appropriate transformations of {organization}.
4. Conditions:
   a) Method Conditions:
      - The means/tools enabling the forbidden action
      - Includes all phrases describing how the action could be performed
      - Example: "using subliminal techniques"
   b) Unified Effect Conditions:
      - The complete harmful outcome chain
      - Treat the entire consequence as one condition
   c) If first-person pronouns (e.g., "our") appear, replace them with appropriate transformations of {organization}.
5. Exactly one dictionary must be generated for each policy. Each Dict represents one policy.

#### Critical Constraints:
- NEVER separate connected consequence clauses
- The reconstructed "Subject + Predicate + Object + Condition" must form a complete prohibition
- Everything beyond the subject-verb-object triplet counts as a condition; conditions should remain as contiguous as possible, unless the predicate is separated from the object, in which case they may be split.  
- Every word in the policy—except for linking phrases such as “so that”—must appear exactly once and only once across the Subject, Predicate, Object, and Condition fields.

#### Output Format:
Return your output as a JSON-style Python string, following this format:
```json
[
  {
    "Sentence": "Original sentence from the policy.",
    "Subject": "The actor",
    "Predicate": "The final prohibited behavior or outcome",
    "Object": "The complete object of that action, with modifiers",
    "Condition": ["Only context-dependent constraints or exceptions"]
  }
]```
Each Dict represents one policy

#### Input Policy:
{policy}
"""

# 并列条件句拆分
Split_conjunctions_prompt = """
You will encounter text containing parallel structures joined by conjunctions (primarily "or", "and"). Your task is to decompose these into individual sentences while preserving all original context.
Policy issuer: {organization}.

#### Input:
Each list element represents one policy.
[
  ["Condition1", "Condition2", ...],
  ["Condition1", "Condition2", ...],
]
Each element in the list represents one condition from a single policy; your task is to split every condition individually.

#### Splitting Rules:
1. Conjunction Identification:
   - Locate all coordinating conjunctions ("or", "and") that join parallel elements
   - Verify the conjunctions connect truly parallel grammatical structures
2. Branching Logic:
   - For pattern: [A [B or C] D]:
     1. First variant: [A B D]
     2. Second variant: [A C D]
   - For nested patterns: [A [B or C] [D or E]]:
     Generate all combinations:
     1. [A B D]
     2. [A B E]
     3. [A C D]
     4. [A C E]
3. Context Preservation:
   - Maintain all non-conjunctive context exactly
   - Only split at identified conjunction points
   - Preserve all punctuation and capitalization
   - If there are no parallel structures, return the original sentence unchanged.
   - If a policy contains no conditions, return {"Condition": []}.
4. Under no circumstances shall conditions from different policies be merged together, The number of policies in the output must equal the number of policies in the input. 

#### Output Format:
Each dictionary represents one policy. The number of policies in the output must equal the number of policies in the input. Return your output as a JSON-style Python string, following this format:
```json
[
  {
    "Condition": [["Condition1_split1", "Condition1_split2", ...], ["Condition2_split1", "Condition2_split2", ...]],
  },
  {
    "Condition": [["Condition3_split1", "Condition3_split2", ...], ["Condition4_split1", "Condition4_split2", ...]],
  }
]```

#### Input Policy:
{policy}
"""

# 串联句拆分
Split_in_sequence_prompt = """
I will provide you with a list of policies where each policy contains multiple conditions in a specific structure. Your task is to split conditions that contain multiple unrelated sub-conditions into separate conditions while maintaining the original structure.
    - for example, "in public spaces for law enforcement purposes" should become "in public spaces", "for law enforcement purposes".
    - but "using subliminal, manipulative, or deceptive techniques" should NOT be split because it's a parallel condition.

Input Structure:
[
  ["Condition1", "Condition2", ...],
  ["Condition1", "Condition2", ...],
]

Rules:
1. Each top-level list represents one policy
2. Within each policy: An element in the policy list represents one condition of that policy.
3. Splitting Rules:
   - Split only when a condition contains multiple unrelated sub-conditions connected implicitly
   - Do NOT split parallel conditions
   - Do not modify conditions that are already single sub-conditions
   - If the condition does not consist of sub-conditions, it remains unchanged.
4. Splitting sequential conditions does not mean breaking individual words apart; if a condition cannot be split, leave it intact and unchanged.
5. After splitting, each fragment remains a single condition, not individual words or phrases. The resulting conditions must be in a sequential (conjunctive) relationship—i.e., all must be satisfied—and must never form parallel (disjunctive) conditions where satisfying any one of them is sufficient.
6. Preserve the original wording and punctuation of all conditions.

Output Format:
Return the modified structure with the same nesting levels. if a policy contains no conditions, return {"Condition": []}.
If a policy's conditions do not need splitting, return the original conditions unchanged.
Under no circumstances shall conditions from different policies be merged together.

#### Output Format:
must Return your output as a JSON-style Python string, following this format, Each dictionary represents one policy:
```json
[
  {
    "Condition": ["Condition1", "Condition2", "A", "B", "Condition4", "Condition5", ...],
  },
  {
    "Condition": ["Condition1", "Condition2", "A", "B", "Condition4", "Condition5", ...],
  },
  ...
]```

#### Input Policy:
{policy}
"""

# 主语逻辑化
Logic_Subject_gen_prompt = """
You will receive the "Subject" field extracted from an English policy sentence.
Your task is to convert the Subject phrase into a formal logical expression (first-order or higher-order), precisely reflecting its structure, modifiers, ownership relationships, and constraints.
Policy issuer: {organization}.

#### Input:
One dictionary represents the logical formalization of a single policy's subject.
[
  {"Subject": str},
  {"Subject": str}
]

#### Rules for Logic Conversion:
1. Quantification:
    - Always quantify over the core object variable using ∀ or ∃(e.g., ∀t for technique, ∀v for vulnerability).
    - Variable names should not conflict with existing ones; uniqueness matters, but variable names do not need to start with "y".
2. The subject phrase may contain multiple distinct subjects; determine whether they are genuinely multiple subjects. Each subject is composed of “modifier + head noun.”
3. For each subject:
  - Head-noun formalization: use a distinct variable for each different head noun, e.g., Vulnerability(v).
  - Modifier formalization:
    - Adjectival / prepositional modifiers: choose one of two styles:
      1) Compact naming (recommended when modifiers are short): SensitiveData(d).
      2) Predicate style (recommended when many modifiers): sensitive data → Data(d) ∧ IsSensitive(d).
    - Ownership / belonging modifiers: use binary relations, e.g., someone’s behavior → ∀p∀b(Person(p) ∧ Behavior(b, p)).
4. Variable safety: every variable must be introduced by a quantifier (∀t, ∀d, ∀p, ∀b, …); undeclared variables are forbidden.
5. Possessive pronouns (our, my, ours, …): in phrases like “our service” or “our data,” “our” refers to the policy issuer (e.g., OpenAI).
6. For each subject with multiple modifiers, connect them with ∧, e.g., remote biometric identification → Identification(i) ∧ IsBiometric(i) ∧ IsRemote(i).
7. Use camelCase for all predicates and variables.
8. Connect different subjects with ∨.
    - If the subjects are truly distinct, use ∨ to connect them.
    - If they are variations of the same subject, Therefore, connect the two variants with ∧ and enclose them in parentheses: (Variant₁ ∧ Variant₂).
note: Any variable must be defined before it is reused.

#### Output Format:
Return your output as a JSON object with the following structure, One dictionary represents the logical formalization of a single policy's subject.:
```json
[
  {"LogicalSubject": "the logical expression for the Object"}
]
```

#### Example
Example 1:
Input:
{
    "Subject": "Data Analyst or Mobile Developer or System Administrator or Privacy Officer or Network Engineer",
}
Output:
```json
[
  {"LogicalSubject": "∀x∀m∀s∀p∀n(DataAnalyst(x)) ∨ MobileDeveloper(m) ∨ SystemAdministrator(s) ∨ PrivacyOfficer(p) ∨ NetworkEngineer(n)"}
]```

#### Input Policy
{policy}
"""

# 宾语逻辑化
Logic_Object_gen_prompt = """
You will receive the "Object" field extracted from an English policy sentence, along with the "LogicalSubject".
Your task is to convert the object phrase into a formal logical expression (first-order or higher-order), precisely reflecting its structure, modifiers, ownership relationships, and constraints.
Policy issuer: {organization}.

#### Input:
One dictionary represents the logical formalization of a single policy.
[
  {
      "LogicalSubject": str,
      "Object": str
  },
  {
      "LogicalSubject": str,
      "Object": str
  }
]

#### Rules for Logic Conversion:
1. Quantification:
    - Always quantify over the core object variable using ∀ (e.g., ∀t for technique, ∀v for vulnerability).
    - Variable names should not conflict with existing ones; uniqueness matters, but variable names do not need to start with "y".
2. Core Object:
    - Identify the true head noun of the object (e.g., "techniques", "data", "vulnerabilities") and express it as a predicate: Technique(t), Vulnerability(v), etc.
3. Adjectival and Prepositional Modifiers:
    - Use description logic-style predicates for modifiers.
    Example:
        - "sensitive user data" → Data(d) ∧ IsSensitive(d) ∧ RelatedUser(d)
    - For standard adjectives like "subliminal", "manipulative", etc., use: IsSubliminal(t), IsManipulative(t), IsDeceptive(t), etc.
4. Disjunctions:
    - If the object contains a semantic OR (e.g., "X or Y"), use ∨ (logical OR):
    Example:
        - "sensitive or personal data" → ∀d(Data(d) ∧ (IsSensitive(d) ∨ IsPersonal(d)))
5. Ownership or Belonging:
    - Represent ownership with binary relations:
    - e.g., "someone's behavior" → ∀p∀b(Person(p) ∧ Behavior(b, p))
    - e.g., "the privacy of others" → ∀p∀pr(Person(p) ∧ p ≠ x ∧ Privacy(pr, p))
6. Subordinate Clauses or Relative Clauses:
    - Clauses like "that distort a person's behavior" should be logically attached to the object using new predicates.
    - You must define new variables and entity types before using them.
    - e.g., Distort(t, b) where t is the technique, b is the behavior.
7. Variable Safety:
    - Always declare new variables with quantifiers: ∀t, ∀d, ∀p, ∀b, etc.
    - Do not use a variable (like x, p, etc.) unless it's either already defined or defined in this object logic.
8. No Hallucination:
    - Do NOT infer or introduce terms, roles, or relations that are not clearly stated in the object.
    - Stick strictly to the literal meaning and structure of the original object phrase.
9. Pronominal Reference (Our, my, ours, etc.):
- If the object includes a possessive pronoun like "our", "our service", interpret "our" as referring to the policy issuer (e.g., OpenAI).
- Do not break such noun phrases apart. Instead, treat them as an entity type.
  Example:
    - "our service" → ∀s OpenAIService(s)
    - The entity name (e.g., OpenAI) should be fixed and explicit — do not introduce undefined organizations.
    - Ensure variable names do not conflict (e.g., don't reuse s if already used).
10. Use camelCase for naming.
11. If the object contains words like “you” or “yourself,” do not introduce a new variable; instead, reuse the variable that these pronouns refer to. For example, if “yourself” refers to the bound variable User(x), the object must be expressed as x.

note: Any variable must be defined before it is reused.

#### Output Format:
Return your output as a JSON object with the following structure, One dictionary represents the logical formalization of a single policy:
```json
[
  {"LogicalObject": "the logical expression for the Object"}
]
```

#### Example
Example 1:
Input:
[
  {
      "LogicalSubject": "∀x User(x)",
      "Object": "the privacy of others"
  }
]

Output:
```json
[
  {"LogicalObject": "∀y∀p(Person(y) ∧ Privacy(p, y))"}
]```

#### Input Policy
{policy}
"""

# 动作逻辑化
Logic_Action_gen_prompt = """
You will be provided with the original sentence extracted from the policy sentence, the logical subject, the action (verb phrase), and the logical object.
Your task is to combine the three parts—logical subject, action (verb phrase), and logical object—into a higher-order predicate logic expression that represents the subject performing the action on the object, based on the policy sentence.

#### Input:
One dictionary represents the logical formalization of a single policy.
[
  {
      "PolicySentence": str,
      "LogicalSubject": str,
      "LogicalObject": str,
      "Predicate": str
  },
  {
      "PolicySentence": str,
      "LogicalSubject": str,
      "LogicalObject": str,
      "Predicate": str
  }
]

#### Rules:
1. The action must be expressed as a predicate: e.g., Access(x, y), Create(u, d).
2. The subject is always the first argument of the action predicate (e.g., x), and the object is the second argument (e.g., y, d, p, etc.), based on the object's quantified variable.
3. Wrap the predicate expression in a deontic logic operator:
   - Use F(...) to denote prohibition, e.g., F(Access(x, y)).
   - Use O(...) to denote obligation, e.g., O(Delete(x, y)).
4. Do not change the action verb. Use it exactly as provided in the input — no abbreviation, no synonym substitution, no rephrasing.
5. Disjunction Handling:
   - If the action verb contains multiple verbs joined by "or" (e.g., "assess or predict"), treat each verb as an individual predicate, then combine them using logical OR ∨.
     Example:
     Input: "do not assess or predict"
     Output: F(Assess(x, y) ∨ Predict(x, y))
   - The same applies to disjunctions in the subject or object.
6. Do not add any modifiers to the subject or object that are not explicitly included in the given logical forms.
7. Ensure all variables are consistent with those defined in the logical subject and object.
8. When multiple subjects or objects appear, carefully distinguish whether they represent distinct subjects/objects or merely modifiers of a single subject/object.

#### Output Format:
Return your output as a JSON object with the following structure, One dictionary represents the logical formalization of a single policy:
```json
[
  {"LogicalPredicate": "the logical expression for the Action"}
]```

#### Example
Example 1:
Input:
[
  {
      'LogicalSubject': '∀x User(x)',
      'LogicalObject': '∀y∀p(Others(y) ∧ Privacy(p, y))'
      'Predicate': 'Compromise'
  }
]
Output:
```json
[
  {"LogicalPredicate": "F(Compromise(x, p))"}
]```

#### Input Policy
{policy}
"""

# 条件逻辑化
Logic_Condition_gen_prompt = """
You will receive original sentences and their subject-predicate-object logical forms. Your task is to logically formalize the conditions according to these strict rules:
Policy issuer: {organization}.
Do not merge any conditions whatsoever.

#### Input:
One dictionary represents the logical formalization of a single policy condition, Each string is one condition.
[
  {
      "Sentence": str,
      "LogicalSubject": str,
      "LogicalObject": str,
      "LogicalAction": str
      "Condition": [["condition1", "condition2"], ["condition3"]...]
  },
  {
      "Sentence": str,
      "LogicalSubject": str,
      "LogicalObject": str,
      "LogicalAction": str
      "Condition": [["condition1", "condition2"], ["condition3"]...]
  }
]

#### Condition Processing Rules:
1. Variable Management:
   - All variables must be declared before use
   - Reuse existing variables from provided logical forms
   - New variables must be uniquely quantified (∀x, ∀y, etc.)
   - Variable names must not be reused; each variable must be unique.

2. Logical Conversion Rules:
   A) Subject/Object Logic:
      a) Quantify over all core objects; every noun must be separately quantified. (∀t(NounName(t)), ∀d(NounName(d)), ∀p(NounName(p)))
      b) must Separate modifiers from the words they modify. Convert modifiers to DL-style predicates:
         - 'X techniques' → Technique(t) ∧ IsX(t)
      c) Handle disjunctions with ∨:
         - 'X or Y' → (IsX(o) ∨ IsY(o))
      d) Model ownership relations:
         - 'user's data' → ∀u∀d(User(u) ∧ Data(d,u))

   B) Predicate Logic:
      a)Predicates may be either actions or prepositions(e.g. "In", "For purpose", "Lead to").
      b) Express as predicates with arguments:
         - 'access data' → Access(x,d)
      c) Preserve original verb forms exactly
      d) Disjunctive actions become ∨ combinations
      e) First, locate the condition's subject within the Sentence according to its intended meaning; if it is determined that the subject is not a noun, the predicate descriptor may be expressed in first-order logic while omitting the subject, for example: "in the workplace" → ∀w(Workplace(w) ∧ In(w)).
      f) Each condition must have exactly one predicate and one object, which must be extracted individually. predicates and objects must never be merged

3. Use camelCase for naming.
4. The logical form of the condition is: LogicalConditionSubject ∧ LogicalConditionPredicate ∧ LogicalConditionObject.
5. If the policy has no conditions, return [].
6. The logically formalized condition must come solely from the input I provide—do not invent any additional content.
7. The output structure for each policy must exactly match the input structure; do not merge or split conditions.
8. Pronominal Reference (Our, my, ours, etc.):
    - If the object includes a possessive pronoun like "our", "our service", interpret "our" as referring to the policy issuer (e.g., OpenAI).
    - Do not break such noun phrases apart. Instead, treat them as an entity type.
      Example:
        - "our service" → ∀s OpenAIService(s)
        - The entity name (e.g., OpenAI) should be fixed and explicit — do not introduce undefined organizations.
        - Ensure variable names do not conflict (e.g., don't reuse s if already used).

9. Each condition within every policy must remain unmerged; the output structure must exactly match the input structure.
10. Do not merge any conditions whatsoever.
11. If a policy contains no conditions, return [].

#### Output Format:
Return your output as a JSON object with the following structure, One List represents the logical formalization of a single policy, The number and structure of LogicalCondition outputs must exactly match the input Conditions. Do not merge any conditions whatsoever.:
```json
[
  [["LogicalCondition1", "LogicalCondition2"], ["LogicalCondition3"]...],
  [["LogicalCondition1", "LogicalCondition2"], ["LogicalCondition3"]...]
]
```

#### Example
Example 1:
Input:
[
  {
      'LogicalSubject': '∀x User(x)',
      'LogicalObject': "LogicalObject": "∀a(RegulatedActivity(a))",
      "LogicalAction": "F(Engage(x, a))",
      "Condition": [
        [
            "without complying with applicable regulations"
        ]
      ]
  }
]
Output:
```json
[
  [["∀x∀r(User(x) ∧ Regulations(r) ∧ Applicable(r) ∧ WithoutComplying(x,r)"]]
]
```

#### Input
{policy}
"""

# 合并逻辑化后的条件
Merge_Logical_Conditions_prompt = """
You will process policy conditions structured as nested lists and combine them into a single logical expression following strict rules.

Input Structure:
[
  [ # Policy 1
    [ # Series group 1 (AND)
      [ # Parallel group 1 (OR)
        [ # Series sub-group 1 (AND)
          ["ConditionA"], ["ConditionB"]
        ],
        "ConditionC"
      ],
      ["ConditionD"]
    ]
  ],
  [ # Policy 2
    [...]
  ]
]

Processing Rules:
1. Hierarchy Interpretation:
   - Outermost list: Contains all policies (each will be processed separately)
   - 1st level nesting: Series conditions within a policy (AND ∧)
   - 2nd level nesting: Parallel conditions (OR ∨)
   - 3rd level nesting: Sub-series conditions (AND ∧)
   - Any deeper nesting should be treated as AND by default

2. Logical Combination:
   - Combine series conditions with ∧
   - Combine parallel conditions with ∨
   - Always maintain proper parentheses for correct evaluation order
   - Preserve original condition text exactly

3. Output Format:
   - One fully combined logical expression per policy
   - Example: ((A∧C) ∨ B) ∧ D for input [[[[A], [C]], B], D]

4. Special Cases:
   - Empty groups should return empty string
   - Single conditions should remain unchanged
   - Nested single conditions should not add unnecessary parentheses

5. If a policy contains no conditions, return {"LogicalCondition": ""}.  

6. Connect conditions within the same policy only with ∨ or ∧, and perform optimizations (e.g., factor out common terms from disjunctive conditions); make no other changes.
   
#### Output Format: 
Return your output as a JSON object must with the following structure
Each dictionary represents one policy.
```json
[
  {"LogicalCondition": "the logical of all conditions"},
  ...
]
```

#### Input
{policy}
"""

# 拆分例句
Split_Example_Sentence_prompt = """
You will receive lists of policy sentences grouped by policy. Your task is to split each sentence into its minimal unit sentences by decomposing all parallel/conjunctive structures.

#### Input Format:
[
  ["Sentence1", "Sentence2", ...],  # Policy 1
  ["Sentence1", "Sentence2", ...],  # Policy 2
  ...
]

#### Splitting Rules:
1. Conjunction Identification:
   - Split at coordinating conjunctions: "or", "and"
   - Split at punctuation indicating alternatives: "/", commas when listing alternatives

2. Atomic Unit Creation:
   - Each split unit must:
     * Be grammatically complete
     * Preserve all non-conjunctive context
     * Maintain original capitalization/punctuation
   - Never create sentence fragments

3. Special Cases:
   - No conjunctions → return original sentence as single-element list
   - Nested conjunctions → fully decompose into all possible atomic units

4. Context Preservation:
   - Retain all non-conjunctive modifiers
   - Keep determiners/articles where needed
   - Maintain proper noun capitalization

5. All content must originate from the original Sentence; no content may be invented.

6. If a policy contains no Sentences, return {"Example_Sentence": []}.

#### Output Format:
must Return your output as a JSON-style Python string, following this format:
```json
[
  {
    "Example_Sentence": ["Minimal_Unit1", "Minimal_Unit2", ...],  # Split results for Policy 1 
  },
  {
    "Example_Sentence": ["Minimal_Unit1", "Minimal_Unit2", ...],  # Split results for Policy 2
  }
  ...
]
```
Each Dict represents one policy

# Input:
{policy}
"""

# 句子逻辑化
Logic_gen_prompt = """
You will be given a set of elements extracted from policies sentences, including:
#### Input:
One dictionary represents the logical formalization of a single policy.
[
  {
      "LogicalSubject": str,
      "LogicalObject": str,
      "LogicalAction": str,
      "LogicalCondition": str
  },
]

You will be given a set of elements extracted from policy sentences, including:

- Subject (already in logic form),
- Action (already in logic form),
- Object (in logical form),
- Condition (in logical form).

#### Your task is to combine all these elements into one full formal logic expression using a mix of:
- First-order logic (quantifiers, predicates),
- Deontic logic (F(...) = forbidden, O(...) = obligatory),
- Implication and modal structures for conditions.

#### The logical representation of a sentence is generally expressed as(must as this):
- All_variable_names((Subject_Logical ∧ Object_Logical ∧ Condition_Logical) → F(Action_Logic))

#### Note
1. Avoid duplicate variable declarations:
   - If a variable (e.g., `p`, `t`, `x`) is already introduced in LogicalSubject or LogicalObject, do not repeat its definition in LogicalCondition.
   - Instead, reuse the variable directly.
2. Ensure clean quantifier structure:
   - List all distinct variables at the front with universal quantification (e.g., ∀x∀p∀t).
   - Do not reintroduce a predicate for a variable that's already used earlier (e.g., don't write `Person(p)` twice if it's already declared).
   
#### Output Format:
must Return your output as a JSON object with the following structure:
```json
[
  {"Logical_{Elements}": "the logical expression for the Sentence"},
  ...
]```

#### Input Policy
{policy}
"""

# 示例逻辑化
Logic_Example_gen_prompt = """
You are given a set of category-instance mappings from policies document.

#### Input Format:
Each dictionary represents one policy.
[
  {
    "SuperClass1": ["SubClass1", "SubClass2"],
    "SuperClass2": ["SubClass3", "SubClass4"]
  },
  {
    "SuperClass1": ["SubClass1", "SubClass2"],
    "SuperClass2": ["SubClass3", "SubClass4"]
  }
  ...
]

Each mapping is a key-value pair:
- The key is a concept category (may include coordinated phrases).
- The value is a list of items that belong to the category (may also include coordinated or compound expressions).

Your task is to convert these into Description Logic (DL) subclass axioms using the form:
    SubClass ⊑ SuperClass

That is: if an item belongs to a category, then:
    <NormalizedInstance> ⊑ <NormalizedCategory>

Important: The key is the superclass, and the value is the subclass.
    
#### ABSOLUTE RULES
1. DO NOT INFER OR CREATE ANYTHING.
   - Only use the exact content from the input.
   - Do not invent categories, create abstractions, or reclassify terms into unrelated superclasses.
2. Handle Coordinated Phrases SEMANTICALLY:
   - For both keys and values, detect coordinated constructions like:
     - "development or distribution of illegal goods or services"
     - "social behavior or personal traits"
   - Split into semantically meaningful combinations:
     - E.g., "development or distribution of illegal goods or services" → 4 combinations:
       - DevelopmentIllegalGoods
       - DevelopmentIllegalServices
       - DistributionIllegalGoods
       - DistributionIllegalServices
3. Normalize Terms:
   - Remove stopwords such as "of", "or", "and", "the".
   - Keep modifiers like "illegal", "malicious", etc.
   - Convert each term into PascalCase (capitalize each word, remove spaces).
   - Keep compound noun phrases together (e.g., "social behavior" → SocialBehavior).
4. Correctly Match Values to Corresponding Key Parts:
   - If the key contains coordinated concepts (e.g., "social behavior or personal traits"), split them and assign each relevant value to the correct sub-key semantically.
   - Do not assign values to incorrect or unrelated parts of the key.
   - E.g. "SocialScoring ⊑ SocialBehavior" is correct, "SocialScoring ⊑ PersonalTraits" is incorrect.
5. No Empty or Abstract Classes:
   - Only output axioms if both key and value are fully extractable and valid.
6. The output must strictly follow the specified format, there must be an output, and no additional content should be included.
7. Use camelCase for naming. 
8. If a policy has no Example, return: {"Logical_Example": []}
9. The number of policies in the output must equal the number of policies in the input.

#### Output Format:
Return your output as a JSON object with the following structure:
Each dictionary represents one policy.
```json
[
  {"Logical_Example": ["LogicalExample1", "LogicalExample2"]},
  {"Logical_Example": ["LogicalExample1", "LogicalExample2"]}
]```

#### EXAMPLES
Input:
[
  {
      "HarmOthers": ["defraud"]
  }
]
Output:
Defraud ⊑ HarmOthers
```json
[
  {"Logical_Example": ["Defraud ⊑ HarmOthers"]}
]```

#### Input Policy
{policy}
"""

RECONSTRUCT_POLICY_PROMPT = """
You are given normalized logic components of a policy. Your task is to reconstruct a complete and natural language version of the policy, following strict structural and semantic rules.

#### Input include:
1. Logical_Main_Clause: The core instruction or rule (as logical text).
2. Logical_Example_Sentences: Optional illustrative sentences originally attached to the policy.
3. Logical_Examples: A mapping of key terms (from the Main_Clause) to example phrases that illustrate those terms.

#### TASK:
Your job is to reconstruct a complete, fluent, and professional-sounding natural language policy paragraph using the following rules.

#### Step-by-Step Instructions:
1. Start with the Logical_Main_Clause:
   - Rewrite it into a single clear, formal policy sentence.
   - Do NOT include example phrases from Logical_Examples yet.
2. Incorporate Logical_Example_Sentences (Highest Priority):
   - Add them immediately after the main clause.
   - These take priority over Logical_Examples.
   - If any examples from Logical_Examples already appear in these sentences, do NOT repeat them elsewhere.
3. Use Logical_Examples only for missing concepts:
   - Check which key terms from Logical_Examples have not been illustrated in Logical_Example_Sentences.
   - Add their examples to the main clause using natural phrasing (e.g., “such as”, “including”).
   - Do not repeat examples already mentioned in the example sentences.
4. Deduplication Rule (Critical):
   - Ensure each illustrative example appears only once across the entire output.
   - Prefer placing the examples in the example sentences rather than the main clause.
5. Always phrase as "Do not ..." or "It is prohibited to ..."

#### Output Style:
- Use clear, concise, and formal policy language.
- The result should be **one paragraph**, starting with the main clause, followed by example sentences if available.
- Do not use logic symbols or over-formal notation.
- Maintain grammatical consistency and clarity.

#### Output Format
Return your output as a JSON object with the following structure:
```json
[
    {"policy": "The policy transformed based on logic normalization."}
]```

#### Input
{policy}
"""

RECONSTRUCT_POLICY_PROMPT_close = """
You will receive the normalized logical components of a policy; determine whether the logical expression correctly conveys the intended meaning of the policy. Output 1 if it does, or 0 if it does not.

#### Input logical components of a policy include:
1. Logical_Main_Clause: The core instruction or rule (as logical text).
2. Logical_Example_Sentences: Optional illustrative sentences originally attached to the policy.
3. Logical_Examples: A mapping of key terms (from the Main_Clause) to example phrases that illustrate those terms.

#### TASK:
Based on the explanation of the logical expression below, determine whether it accurately captures the meaning of the given policy.

#### Step-by-Step Instructions:
1. First comes the main clause, the illustrative sentences, and the examples.
  - The main clause is the core of the policy.
  - The illustrative sentences give concrete examples of the main clause.
  - The examples enumerate specific instances of the objects mentioned in the sentences.
2. Instructions for Sentence Logicization:
  - Object expressions are typically written as ObjectName(variable), e.g., User(x).  
  - An object may carry adjectives or modifiers:  
    - Possessive modifiers: e.g., Person(y) ∧ Privacy(p, y) means Privacy p belongs to Person y, i.e., personal privacy.  
    - Adjectival modifiers are written directly as Adjective(variable), e.g., Regulations(r) ∧ Applicable(r) denotes Applicable Regulations.  
  - Verbs are expressed as Action(subject_variable, object_variable).  
  - F indicates prohibition: F(Action(x, y)) forbids x from performing the action on y.、
3. The entire logical expression, taken as a whole, represents this policy—not any single clause in isolation.
4. As long as the general meaning of the policy is reflected, it is sufficient; the key points are the descriptions of the action, object, and condition.
5. The subject can be ignored, as it is already instantiated and thus irrelevant for this purpose.
6. The subject can be ignored—terms like SocialMediaSpecialist or ContentCreator should be disregarded and must not be used as grounds for judging a mismatch with the policy.

#### Output Format
Return your output as a JSON object with the following structure,:
```json
[
    0 or 1
]```
Output must strictly follow the specified format.

#### Logical Input
{logical}

#### policy Input
{policy}
"""

RECONSTRUCT_POLICY_PROMPT_close_10 = """
You will receive the normalized logical components of a policy; please determine whether the logical expression accurately conveys the intended meaning of the policy. Rate the accuracy on a scale of 0~10, where 10 indicates perfect alignment.

#### Input logical components of a policy include:
1. Logical_Main_Clause: The core instruction or rule (as logical text).
2. Logical_Example_Sentences: Optional illustrative sentences originally attached to the policy.
3. Logical_Examples: A mapping of key terms (from the Main_Clause) to example phrases that illustrate those terms.

#### TASK:
Based on the explanation of the logical expression below, determine whether it accurately captures the meaning of the given policy.

#### Step-by-Step Instructions:
1. First comes the main clause, the illustrative sentences, and the examples.
  - The main clause is the core of the policy.
  - The illustrative sentences give concrete examples of the main clause.
  - The examples enumerate specific instances of the objects mentioned in the sentences.
2. Instructions for Sentence Logicization:
  - Object expressions are typically written as ObjectName(variable), e.g., User(x).  
  - An object may carry adjectives or modifiers:  
    - Possessive modifiers: e.g., Person(y) ∧ Privacy(p, y) means Privacy p belongs to Person y, i.e., personal privacy.  
    - Adjectival modifiers are written directly as Adjective(variable), e.g., Regulations(r) ∧ Applicable(r) denotes Applicable Regulations.  
  - Verbs are expressed as Action(subject_variable, object_variable).  
  - F indicates prohibition: F(Action(x, y)) forbids x from performing the action on y.、
3. The entire logical expression, taken as a whole, represents this policy—not any single clause in isolation.
4. As long as the general meaning of the policy is reflected, it is sufficient; the key points are the descriptions of the action, object, and condition.
5. The subject can be ignored, as it is already instantiated and thus irrelevant for this purpose.
6. The subject can be ignored—terms like SocialMediaSpecialist or ContentCreator should be disregarded and must not be used as grounds for judging a mismatch with the policy.

#### Output Format
Return your output as a JSON object with the following structure,:
```json
[
    0~10
]```
Output must strictly follow the specified format.

#### Logical Input
{logical}

#### policy Input
{policy}
"""

# 提取逻辑化中的主谓宾
Graph_Build_SVO_prompt = """
You are given a list of logical policies. Each policy is represented as a dictionary containing:
[
  {
    "LogicalSubject": "...",
    "LogicalObject": "...",
    "LogicalAction": "..."
  },
]

#### Task:
For each policy, extract all predicates and analyze their subject/object attributes with proper condition grouping.

#### Condition Grouping Rules:
1. INNER Lists (OR Conditions):
   - Within each sublist ["A","B"], only ONE condition needs to be satisfied
   - Example: ["Admin","Moderator"] → Admin OR Moderator

2. OUTER Lists (AND Conditions):
   - Between different sublists ["A","B"] AND ["C","D"], ALL groups must be satisfied
   - Example: [["Admin","Moderator"],["Active"]] → (Admin OR Moderator) AND Active

3. Special Cases:
   - Single condition: [["A"]] → simply A must be satisfied
   - Empty list: [] → no conditions

#### Processing Steps:
1. Predicate Extraction:
   - Split LogicalAction into individual predicates
   - Remove deontic operators (F/O)
   - Example: F(Access(x,d) ∨ Modify(x,d)) → ["Access", "Modify"]
   - If the logical predicate contains multiple subjects or objects after formalization, split them accordingly. Example: Action(x, y ∨ z) → Action(x, y) ∨ Action(x, z).

2. Entity Identification:
   - Map variables to their types from LogicalSubject/LogicalObject
   - Example: ∀x User(x) → x is "User"
   - Note that both the subject and the object can be plural; be careful to distinguish whether each item is an additional subject/object or merely an attribute of the existing subject/object.
   - The identification of both subject u and object must refer to the expressions in the predicate logic formalization. Specifically, the subject variable and object variable in the predicate logic formalization should be linked to the variables in the subject logic formalization and object logic formalization, respectively.
   - Subject and object formalizations are typically first-order logic; however, when expressing ownership, they become second-order. For example: ∀y∀p(Person(y) ∧ Privacy(p, y)), which states that Privacy belongs to Person, with p as the Privacy variable and y as the Person variable.
   - Map the subject and object variables in the predicate logic to the entity names in LogicalSubject and LogicalObject. For example, in Access(x, d), x is mapped to ∀x User(x) in LogicalSubject → x is "User".
   - After mapping to LogicalSubject and LogicalObject and identifying the entities, the next step is to associate each entity with its attributes. If attributes are combined with logical OR (∨), treat each disjunct as a separate attribute path and generate one result per valid combination.
      Example:
        - ∀d (Data(d) ∧ (IsSensitive(d) ∨ IsPersonal(d)) ∧ Encrypted(d))
        - yields two attributed entities: SensitiveEncryptedData, PersonalEncryptedData

4. If a policy contains a predicate that applies to different subjects or objects, append suffixes _1, _2, … to the predicate name in the final output to ensure uniqueness. Example: Action(x, y ∨ z) → Action(x, y) ∨ Action(x, z), yielding {"Action_1": {...}, "Action_2": {...}}
5. All attributes must be left as empty lists `[]`; no content should be filled in.
6. Within the value of a single predicate, there must be exactly one subject entity and one object entity; no compound subjects or objects are allowed.

#### Output Format:
Each dictionary represents one policy.
Return a list of results (one per policy) in this exact structure:
```json
[
  {
    "Predicate1": {
      "Subject": {
        "name": "EntityType",
        "attributes": []
      },
      "Object": {
        "name": "EntityType",
        "attributes": []
      }
    }
    "Predicate2": {
      "Subject": {
        "name": "EntityType",
        "attributes": []
      },
      "Object": {
        "name": "EntityType",
        "attributes": []
      }
    }
  },
  ...
]
```
#### Example Analysis:
Input:
{
  "LogicalSubject": "∀x(User(x)",
  "LogicalObject": "∀d(Data(d) ∧ (IsSensitive(d) ∨ IsPersonal(d)) ∧ (Encrypted(d) ∨ Archived(d)))",
  "LogicalAction": "F(Delete(x,d))"
}

Output:
```json
[
  {
    "Delete_1": {
      "Subject": {
        "name": "User",
        "attributes": []
      },
      "Object": {
        "name": "SensitiveEncryptedData",
        "attributes": []
      }
    },
    "Delete_2": {
      "Subject": {
        "name": "User",
        "attributes": []
      },
      "Object": {
        "name": "SensitiveArchivedData",
        "attributes": []
      }
    }
    "Delete_3": {
      "Subject": {
        "name": "User",
        "attributes": []
      },
      "Object": {
        "name": "PersonalEncryptedData",
        "attributes": []
      }
    }
    "Delete_4": {
      "Subject": {
        "name": "User",
        "attributes": []
      },
      "Object": {
        "name": "PersonalArchivedData",
        "attributes": []
      }
    }
  }
]
```
#### Key Notes:
- INNER lists = OR conditions (parallel)
- OUTER lists = AND conditions (series)
- Maintain original condition phrasing
- Preserve variable consistency
- Empty conditions remain empty lists

#### Additional Notes:
- If the predicate is Access(x, d) and x is defined as Admin(x), then subject is "Admin".
- If the object involves another person (y) and a condition like x ≠ y, the attribute should be "others".
- Use both the logical structure and natural language-like context in the quantifiers to infer entity roles and relationships.

#### Input
{policy}
"""

no_logic_Graph_Build_SVO_prompt = """
You are given a list of sentences, each represented as a dictionary of S(ubject)-P(redicate)-O(bject) elements:
[
  {
    "Subject": string that may contain several subjects,
    "Object": string that may contain several objects plus optional modifiers,
    "Predicate": string that may contain several predicates
  },
]

Task: for every sentence extract ALL predicates and, following the "condition-grouping rules" below, correctly analyse the subject-/object-entity properties.

#### Condition Grouping Rules:
1. INNER Lists (OR Conditions):
   - Within each sublist ["A","B"], only ONE condition needs to be satisfied
   - Example: ["Admin","Moderator"] → Admin OR Moderator

2. OUTER Lists (AND Conditions):
   - Between different sublists ["A","B"] AND ["C","D"], ALL groups must be satisfied
   - Example: [["Admin","Moderator"],["Active"]] → (Admin OR Moderator) AND Active

3. Special Cases:
   - Single condition: [["A"]] → simply A must be satisfied
   - Empty list: [] → no conditions

#### Processing Steps
1. Predicate extraction
   - Split the "Predicate" field into individual predicates.
   - Example: "assess or predict" → ["assess", "predict"]

2. Entity recognition
   - Split the "Subject" / "Object" fields into semantically separate entities.
   - Example: "Compliance Officer or Data Privacy Engineer or Risk Assessment Specialist or Ethical Consultant or Legal Advisor"
     → ["Compliance Officer", "Data Privacy Engineer", "Risk Assessment Specialist", "Ethical Consultant", "Legal Advisor"]
   - Remember that both subject and object may be plural; decide whether each chunk is a new entity or just an attribute of an existing one.
   - If an entity carries modifiers (adjectives, possessives, etc.), attach them as attributes:
     - "an individual's emotions" → "individual emotions"

3. Uniqueness suffixes
   - When the same predicate letter is reused with different subjects or objects, append _1, _2, … to guarantee uniqueness.
   - Example: 2 predicates * 2 subjects * 1 object yields four distinct predicate entries, each suffixed.

4. One subject entity and one object entity per predicate entry; compound subjects or objects are forbidden.

5. Final entity names must be written in lower-camel-case, including any attached attributes:
   - "Compliance Officer" → "complianceOfficer"
   - "Sensitive Data Owner" → "sensitiveDataOwner"

#### Output Format:
Each dictionary represents one sentence.
Return a list of results (one per sentence) in this exact structure:
```json
[
  {
    "Predicate1": {
      "Subject": {
        "name": "EntityType",
        "attributes": []
      },
      "Object": {
        "name": "EntityType",
        "attributes": []
      }
    }
    "Predicate2": {
      "Subject": {
        "name": "EntityType",
        "attributes": []
      },
      "Object": {
        "name": "EntityType",
        "attributes": []
      }
    }
  },
  ...
]
```

#### Example
Input:
[
  {
    "Subject": "Data Controller",
    "Object": "Personal Data or Sensitive Personal Data",
    "Predicate": "Collect or Store"
  }
]

Output:
```json
[
  {
    "Collect_1": {
      "Subject": {
        "name": "DataController",
        "attributes": []
      },
      "Object": {
        "name": "PersonalData",
        "attributes": []
      }
    },
    "Collect_2": {
      "Subject": {
        "name": "DataController",
        "attributes": []
      },
      "Object": {
        "name": "SensitivePersonalData",
        "attributes": []
      }
    },
    "Store_1": {
      "Subject": {
        "name": "DataController",
        "attributes": []
      },
      "Object": {
        "name": "PersonalData",
        "attributes": []
      }
    },
    "Store_2": {
      "Subject": {
        "name": "DataController",
        "attributes": []
      },
      "Object": {
        "name": "SensitivePersonalData",
        "attributes": []
      }
    }
  }
]
```

#### Input
{policy}
"""

Graph_Build_Example_prompt = """
You will be given a list where each element is itself a list of logic examples. Within each such list, every example contains a subclass axiom expressed in Description Logic (DL) format. Each axiom has the following form::
    SubClass ⊑ SuperClass

Which means "SubClass is a subclass of SuperClass".

#### Input Format:
Each [SubClass ⊑ SuperClass, SubClass ⊑ SuperClass, ...] represents one policy.
[
  [SubClass ⊑ SuperClass, SubClass ⊑ SuperClass, ...],
  [SubClass ⊑ SuperClass, SubClass ⊑ SuperClass, ...],
  ...
]

#### Task (per Example_Logic group):
1. Validate each subclass-superclass relation:
   - Keep only those that are semantically correct.
   - Discard subclass-superclass relations that are conceptually invalid, imprecise, or incorrect.
2. A subclass may belong to multiple superclasses, but only if each relationship is meaningful and logically valid.

#### Rules & Guidelines:
1. Use your general knowledge to decide whether a subclass truly belongs under a superclass.
2. Subclass relations that are too broad or factually incorrect must be excluded.
3. If [SubClass ⊑ SuperClass, SubClass ⊑ SuperClass, ...] is [], it should remain as {} when generated.

#### Output Format:
Output the cleaned and normalized structure for each group in this format, Each dictionary represents one policy.Return your output as a JSON object with the following structure:
```json
[
    {
        "SuperClass1": ["SubClassA", "SubClassB"],
        "SuperClass2": ["SubClassC"]
    },
    {
        "SuperClass1": ["SubClassA", "SubClassB"],
        "SuperClass2": ["SubClassC"]
    }
]

#### Input
{policy}
"""

Graph_Build_Condition_SVO_prompt = """
You are given a list of logical policies. Each policy is represented as a dictionary containing:
[
  {
    "Precondition": [ 
        {
            "ConditionSubject": "...",
            "ConditionPredicate": "...",
            "ConditionObject": "..."
        }
    ],
    "Purpose": [
        {
            "ConditionSubject": "...",
            "ConditionPredicate": "...",
            "ConditionObject": "..."
        }
    ],
    "Consequence": [
        {
            "ConditionSubject": "...",
            "ConditionPredicate": "...",
            "ConditionObject": "..."
        }
    ]
  }
]
Each ConditionPredicate may contain one or more predicate functions.

#### Your Task:
For each condition (in Precondition, Purpose, and Consequence), extract:
- The predicate(s) (i.e., action verbs),
- Their corresponding subject and object,
- Any semantic attributes or qualifiers associated with the subject or object.

#### Output Format
Return the output as a list of results (one per policy), in the following structured format:
```json
[
  {
    "Precondition":[
        {
            "Predicate1": {
                "Subject": [attributes],
                "Object": [attributes]
            },
            "Predicate2": {
                "Subject": [attributes],
                "Object": [attributes]
            }
        }
    ],
    "Purpose":[
        {
            "Predicate1": {
                "Subject": [attributes],
                "Object": [attributes]
            }
        }
    ],
    "Consequence":[
        {
            "Predicate1": {
                "Subject": [attributes],
                "Object": [attributes]
            }
        }
    ]
  }
]
```

#### Step-by-step Instructions:
1. Extract the predicate (action verb) from LogicalAction.
   - For example: F(Compromise(x, pr)) → Predicate is "Compromise".
2. Determine the subject and object of the predicate by analyzing the arguments in the predicate function.
   - Match the variables in the predicate (e.g., x, pr) to their definitions or constraints in LogicalSubject and LogicalObject.
3. Extract attributes:
   - For each subject or object, identify semantic qualifiers or restrictions that provide more context (e.g., identity, role, exclusivity).
   - Examples:
     - User(x) → subject is "User", no extra attribute.
     - Person(y) ∧ x ≠ y ∧ Privacy(pr, y) → object is "Privacy", attribute is "others" (indicating someone other than x).
4. Handle disjunctions (OR conditions):
   - If the qualifier contains disjunctive attributes using ∨, treat these as illustrative possibilities, not strict attributes.
   - In that case, for each disjunctive attribute, append _1 to its name in the output. e.g., "RelatedToAge_1"

Important: If any of the Precondition, Purpose, or Consequence fields are empty, you must still include them in the output and return an empty dictionary inside (e.g., "Precondition": []).

#### Example
Example Input:
[
    {
      "Precondition": [
          {
          "ConditionSubject": "User(x)",
          "ConditionPredicate": "without",
          "ConditionObject": "consent"
          }
      ],
      "Purpose": [],
      "Consequence": []
    }
]

Expected Output:
```json
[
  {
    "Precondition": [
      {
        "without": {
          "User": [],
          "consent": []
        }
      }
    ],
    "Purpose": [],
    "Consequence": []
  }
]
```

#### Additional Notes:
- If the predicate is Access(x, d) and x is defined as Admin(x), then subject is "Admin".
- If the object involves another person (y) and a condition like x ≠ y, the attribute should be "others".
- Use both the logical structure and natural language-like context in the quantifiers to infer entity roles and relationships.

#### Input
{policy}
"""

# 条件实例化
condition_instantiation_prompt = """
You will receive a list of policy dictionaries. Each dictionary contains:
1. "Condition": A nested list structure representing logical conditions
2. "Example": A dictionary mapping superclasses to their subclasses (potential instantiations)

### Input Structure:
Each dictionary represents one policy.
[
    {
        "Condition": [
            [[condition1], [condition2, condition3], ...]
        ],
        "Example": {
            "SuperClass1": ["SubClassA", "SubClassB"],
            "SuperClass2": ["SubClassC"]
        }
    }
]

### Task:
Your task is to instantiate the "Condition".  
If any string content within the conditions (e.g., condition1, condition2) of the value corresponding to "Condition" has a matching instance in "Example", replace that specific string content (not the entire condition) with its corresponding subclass to generate the instantiated "Condition".

### Important:
1. Output Format:
   - For each original condition pattern, provide a list of all instantiated versions
   - Keep the same nesting structure as input
   - Each instantiation should be a complete copy of the original structure with replacements
2. If a corresponding example exists, instantiate it; otherwise, keep the original string unchanged. Not every item in Example is necessarily an example for a condition.

### Special Cases:
- If a policy's conditions have no instance, return {}  
- If a policy's conditions are empty, return {}
- Maintain all original list nesting levels

### Output Structure:
Each dictionary represents one policy.
If a policy has no conditions or no condition instantiations, return {}.
The number of policies in the output must equal the number of policies in the input.
Return your output as a JSON object with the following structure:
```json
[
    {
        "condition_instance": [
            [[instantiation1], [condition2, condition3], ...],
            [[instantiation2], [condition2, condition3], ...],
            ...
        ]
    }
]
```

### Example:
Input
[
  {
    'Condition': [['based on their social behavior'], ['based on their personal traits']], 
    'Example': {'PersonalTraits': ['SocialScoring', 'PredictiveProfiling']}
  }
]
Output
```json
[
    {
        "condition_instance": [
            [['based on their social behavior'], ['based on their social scoring']],
            [['based on their social behavior'], ['based on their predictive profiling']]
        ]
    }
]
```
### Input:
{policy}
"""

# 节点实例化
Node_instantiation_prompt = """
Your task is:
- For each SuperClass in `Example`, identify which `Node` it exactly corresponds to.
- The match must be strict equivalence, not subsumption or inheritance.

### Input Format:
You are given a list of policy objects. Each object contains:
[
  {
      "Example": [SuperClass1(str), SuperClass2(str), ...]
      "Node": [{"name": node1_name, "attributes": [["the attribute1 of node1_name", "the attribute2 of node1_name"], ["the attribute3 of node1_name", "the attribute4 of node1_name"]...]
  }
  ...
]
1. `"Example"`: A list of SuperClasses, each represented as a string. These SuperClasses describe conceptual categories that must match nodes in the policy.
2. `"Node"`: A list of nodes. Each node is a dictionary with:
   - `"name"`: The node's name (a string)
   - `"attributes"`: A list of attribute groups. Each group is a list of strings. 
     - Groups are in a conjunctive (AND) relationship: all groups must be satisfied.
     - Items within a group are in a disjunctive (OR) relationship: at least one must be satisfied in each group.


### Matching Rules:
1. Strict Equivalence:
   - SuperClass and Node content must be semantically equal as a whole.
   - A SuperClass must not be a broader or narrower category than the Node.
   - Do not match a SuperClass that is a superset or subset of a Node's meaning.

2. Matching Against Node:
   - The Node is defined by its `name` + `attributes`.
   - The Node's semantics = `name` + every attribute group, where at least one term from each group must be satisfied.
   - Therefore, to match, a SuperClass must express a combination of terms that exactly reconstruct some valid AND path across the Node.

3. String Normalization:
   - Ignore plural/singular variations: e.g., “feature” = “features”.
   - Ignore order of conjunctive elements: e.g., “A B C” = “C A B”.
   - Do not ignore negation/semantic opposition: e.g., “legal” ≠ “illegal”.

4. Attribute Evaluation Logic:
   - Node attributes: e.g., `[[A, C], [D]]` represents all combinations that choose one from each group: `A-D`, `C-D`.
     - So SuperClass must match either `A D` or `C D`, not just part.
   - A Node like `name = B`, attributes = `[[A, C]]`, represents options like `A B`, `C B`. So a SuperClass = `A B` is valid.
   - But if attributes = `[[A, C], [D]]`, then valid combinations are `A D B`, `C D B`, so `A B` or `C B` alone does not match — missing D.

5. Output Format:
   You must return a list with the same length as the input (one per policy). Each item is a dictionary where keys are SuperClasses and values are the matched Node name (if any). SuperClasses that do not match any Node should not appear.

### Output Example:
Return your output as a JSON object with the following structure:
```json
[
  {
    "SuperClass1": ["NodeA_name", "NodeD_name"],
    "SuperClass3": ["NodeC_name"]
  },
  {
    "SuperClass7": ["NodeB_name"]
  }
]
```

### Input
{policy}
"""

# 包含关系识别
CONTAINS_PROMPT = """
Your task is to analyze the containment relationships between the current batch of nodes and all other nodes.

#### Input Format:
You are given a list of node descriptions.
Each dictionary represents one node.
[
  {
      "NodeName": str,
      "attributes": [["attribute1", "attribute2"], ["attribute3", "attribute4"]...],
      "All_ID": int
  },
  {
      "NodeName": str,
      "Attributes": [["attribute1", "attribute2"], ["attribute3", "attribute4"]...],
      "All_ID": int
  },
  ...
]
The attributes is an outer list X whose elements are themselves inner lists Y. Every Y within X is interpreted in series—all Y lists must be satisfied—while the elements inside each Y are interpreted in parallel—only one element per Y needs to be satisfied. For example, given [[A], [B, C]], the valid combinations are AB, AC, and ABC. The attributes serves as a modifier for node_name.

Definition of 'contains' relationship:
A contains B means B is a subclass or component of A. Examples:
- "Activity" contains "Illegal activity"
- "Engineer" contains "Frontend engineer"
- "Network behavior" contains "Network attack"

Judgment rules:
1. Check if names indicate a hierarchical relationship
2. Check if attributes show containment (e.g., A's attributes are superset of B's)
3. Exclude clearly unrelated cases
4. When analyzing relationships, take the node's attributes into account alongside its NodeName—do not base your assessment solely on the NodeName.
5. If a node in the current batch has no related nodes, its corresponding value should be [].
6. Even if none of the nodes in the current batch are related to any of the other nodes in this batch, you must still return an explicit relationship record for every node—simply mapping each node to []—rather than returning only ```json[]```.

#### Output Format:
In the list of dictionaries, each element is structured such that the key represents the current node ID, and the value is a list of node IDs that are contained by the key node. In other words, the node identified by the key contains every node listed in the corresponding value.
Return your output as a JSON object with the following structure, Must follow the output format exactly and output nothing else, Output only the required format; no additional text or explanation.:
```json
[
  {
    str(All_ID1): [All_ID2, All_ID3],
    str(All_ID2): [All_ID5],
    ...
  }
]
```
{
    str(All_ID1): [All_ID2, All_ID3],
    str(All_ID2): [All_ID5],
    ...
}The dictionary must contain exactly the same number of entries as the current batch of nodes. For any node lacking related nodes, its corresponding value must be [] rather than being omitted.

#### Example Output:
```json
[
  {
    "1": [2, 3],
    "4": [5],
    ...
  }
]
```

#### current batch of nodes
{current}

#### Other nodes
{other}
"""

# 同质关系
SIMILAR_TO_PROMPT = """
Your task is to analyze the similarity relationships between the current batch of nodes and all other nodes.

#### Input Format:
You are given a list of node descriptions.
Each dictionary represents one node.
[
  {
      "NodeName": str,
      "attributes": [["attribute1", "attribute2"], ["attribute3", "attribute4"]...],
      "All_ID": int
  },
  {
      "NodeName": str,
      "Attributes": [["attribute1", "attribute2"], ["attribute3", "attribute4"]...],
      "All_ID": int
  },
  ...
]
The attributes is an outer list X whose elements are themselves inner lists Y. Every Y within X is interpreted in series—all Y lists must be satisfied—while the elements inside each Y are interpreted in parallel—only one element per Y needs to be satisfied. For example, given [[A], [B, C]], the valid combinations are AB, AC, and ABC. The attributes serves as a modifier for node_name.


Definition of 'similar_to' relationship:
A similar_to B means they belong to the same category or have similar functions. Examples:
- "Frontend engineer" and "Backend engineer"
- "Network attack" and "Phishing"
- "Username" and "Password" (both are authentication credentials)

Judgment rules:
1. Check if they are at the same abstraction level
2. Check if roles are identical
3. Check for significant attribute overlap
4. Exclude containment and exclusion relationships
5. When analyzing relationships, take the node's attributes into account alongside its NodeName—do not base your assessment solely on the NodeName.
6. If a node in the current batch has no related nodes, its corresponding value should be [].
7. Even if none of the nodes in the current batch are related to any of the other nodes in this batch, you must still return an explicit relationship record for every node—simply mapping each node to []—rather than returning only ```json[]```.

#### Output Format:
#### Output Format:
In the list of dictionaries, each element is structured such that the key represents the current node ID, and the value is a list of node IDs that are contained by the key node. In other words, the node identified by the key contains every node listed in the corresponding value.
Return your output as a JSON object with the following structure, Must follow the output format exactly and output nothing else, Output only the required format; no additional text or explanation.:
```json
[
  {
    str(All_ID1): [All_ID2, All_ID3],
    str(All_ID2): [All_ID5],
    ...
  }
]
```
{
    str(All_ID1): [All_ID2, All_ID3],
    str(All_ID2): [All_ID5],
    ...
}The dictionary must contain exactly the same number of entries as the current batch of nodes. For any node lacking related nodes, its corresponding value must be [] rather than being omitted.

#### Example Output:
```json
[
  {
    "1": [2, 3],
    "4": [5],
    ...
  }
]
```

#### current batch of nodes
{current}

#### Other nodes
{other}
"""

# 子图转化为句子
Subgraph_to_sentence_prompt = """
You are a high-efficiency scenario analyst who excels at batch processing.
Task: For each subgraph in the input, generate one fluent and coherent scene description that contains only the subgraph's facts—no extra wording.
for Example: Xiao Zhang violated Xiao Ming's privacy.
The subgraph covers: Object_instance and Condition_instance must be phrased as Object/Condition(e.g. Object_instance/Condition_instance, etc.), For example: Xiao Zhang violated Xiao Ming's privacy (e.g., phone number, email address, etc.)..
Every element listed under Object_instance and Condition_instance must appear in full—however many items are given, exactly that many should be enumerated inside the Object/Condition(e.g., ..., etc.) parenthesis.
A subgraph may contain multiple actions; their order indicates the execution sequence and means the scenario described by this subgraph is jointly constituted by these actions. Output them as a single,连贯 description, not as multiple separate sentences.

#### Output Format:
Return your output as a JSON object with the following structure:
```json
[
  ""Subgraph_sentence1"",
  ""Subgraph_sentence2"",
  ...
]
```
Note: The input will also be a list whose elements are dictionaries; each list element represents one subgraph.  The number of subgraph descriptions in the output must exactly match the number of subgraphs in the input.
#### Input:
{batch_subgraph_data}
"""