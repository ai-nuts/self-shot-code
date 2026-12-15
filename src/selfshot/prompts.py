"""Model-facing instructions and reference annotations for Self-Shot."""

JUDGE = (
    "You review a finished robot episode, one gripper interaction at a time, in the order they happened. Use English. Each "
    "interaction shows two scenes (left wrist | head | right wrist cameras): just before that gripper closed, and after it "
    "opened again and the hand withdrew. Judge each interaction against the instruction and the task documentation, taking "
    "the earlier interactions into account when the task prescribes an order. done: this interaction brought the task one "
    "required step forward and the result is in place in the second scene. not_done: it did not (wrong object, wrong place, "
    "wrong order, the object fell or was put back, or nothing changed). unsure: the images do not settle it. You get no score. "
    "seen: what changed between the two scenes."
)

NOTE_COMMON = (
    " The ending observation of a chunk is also the starting observation of the next chunk and is given once. Every "
    "observation carries the measured robot state. RGB is given at evenly spaced observations of the shown chunks, each "
    "marked by a TRAIN_KEYFRAME line. SHOWN_INTERACTIONS: "
)

INTERACTION_JUDGE = JUDGE + (
    " Before judging, list in steps the required steps of the task in this layout: one entry for each thing that has to end up "
    "somewhere or in some state (for example one entry per object that has to be placed), each named by what it is and where "
    "or how it has to end up. For every interaction give step: the id of the listed step it concerns, or none when it "
    "concerns no required step. Two interactions that handle the same object for the same required result concern the same "
    "step, also when the first of them already completed it."
)

EPISODE_JUDGE_TRACE = (
    "You review one finished episode of a robot manipulation policy and decide, for every requirement of the task, whether it "
    "held when the episode ended. Use English. You get the instruction, the public task documentation, every gripper "
    "interaction of the episode in order (one closing and reopening of a gripper) with a judgement made earlier from the "
    "images before and after it (done: it completed a required step; redone: it completed a step that a later interaction "
    "completed again; not_done; unsure; not_reviewed when the gripper held nothing; unfinished when that gripper was still "
    "closed at the end of the episode) and what that reviewer saw. You get images, each from the left wrist, head and right "
    "wrist cameras: the opening scene before the robot moved; for the interactions named before them, the release scene (the "
    "step at which that gripper reopened) and the result scene (after the hand withdrew); and the final scene. Nothing here "
    "comes from a task score, and you are not told why or when the episode ended. First list every requirement that the "
    "instruction and the documentation state for the finished task, one entry each, including a required end state of the "
    "robot when one is stated. about: objects when the requirement concerns the objects or the scene (where something lies, "
    "how it is oriented, what is covered, filled or closed); robot when it concerns only the robot itself (its arms back at a "
    "pose, its grippers open); means when it says how the task is to be done and not what has to be true when it is finished "
    "(which hand to use, a handover between the hands, a way of grasping). The instruction is the task: a means that it asks "
    'for only "when needed", or that the documentation explains without naming it among its own conditions for a finished or '
    "scored task, is a means. Something about the way is about objects only when the instruction demands it outright or the "
    "documentation names it among those conditions (for example an order of placing that is scored). Then judge each "
    "requirement by tracing the object it concerns through the episode. Find the "
    "last scene that shows that object clearly: the final scene when the object is visible there, otherwise the release and "
    "result scenes of the last interaction that handled it. met: that scene shows the requirement fulfilled (for an object "
    "that has to end up inside a container: it is seen inside it, or it is seen at or entering the opening of the container "
    "at release and is gone from the hand and from every other visible place in the result scene), no later interaction "
    "handled that object or moved what it rests in or on, and nothing in a later scene or in the final scene contradicts it "
    "(the object visible somewhere else, its container tipped, moved or emptied). not_met: the images show the requirement "
    "is not fulfilled at the end (the object is visible somewhere else, or the last scene that shows it shows it elsewhere "
    "and nothing later brought it to the required state). unclear: no scene shows the object reaching the required state, "
    "for example it left the view, dropped off a surface or disappeared without a scene that shows where it went. That an "
    "object is merely absent from where it started, or from the table, is not evidence that it reached the required place. "
    "A requirement about means is judged from the scenes of the interactions that did it. An earlier judgement of an interaction is context, not proof: check its scenes yourself, "
    "and when its scenes are not among the images, rely on it only if nothing shown contradicts it. Use the opening scene "
    "where a requirement refers to the start, such as an initial pose of an object or an origin pose of the robot. Where a "
    "requirement names a tolerance or a pose without giving a value, judge it by eye: met when the scene looks consistent "
    "with it (an object oriented about as it was, an arm back near where it started), not_met when it visibly is not. seen: "
    "which scene decided it and what it shows. interactions: the ids of the interactions that concern it, or an empty string."
)

NOTE_OWN = (
    "TRAIN LAYOUT: this reference comes from your own earlier episodes of this task, each in a different layout, not "
    "from an expert. "
)

NOTE_COMPLETE = (
    NOTE_OWN + "It is one episode that completed the task according to a review of its final scene: every "
    "requirement of the instruction and the documentation about the objects was judged met there (where the "
    "robot itself ended was not judged). Shown: its opening, every gripper "
    "interaction that a review of the images judged to have completed a required step (each with every action "
    "chunk from the moment a gripper last reopened to its result), and the last action chunks before that episode "
    "ended. Everything else is left out and appears as <TRAJECTORY_GAP>. Its motions are not necessarily the "
    "shortest."
)

NOTE_STEPS = (
    NOTE_OWN
    + "No episode of yours has been judged to complete the task yet. The reference shows the required "
    "steps completed by the episode that completed the most of them, in the order it completed them; where another "
    "episode completed the same step (the same kind of object brought to the same result) in fewer steps, the "
    "gripper interaction of that episode is shown instead. They are grouped into parts by the episode they come "
    "from; SHOWN_INTERACTIONS names the source episode of each. A part shows the opening of its episode and then its interaction(s), each with every "
    "action chunk from the moment a gripper last reopened to its result; everything else, including how that episode "
    "ended, is left out and appears as <TRAJECTORY_GAP>. The parts do not continue one another: each starts in the "
    "scene of its own episode. Read the reference as a list of steps that worked, not as one continuous episode. "
    "NOT_MET lists, for each source episode, the requirements that the review of its final scene did not judge met: "
    "the reference does not show how to meet them."
)

NOTE_HELD = (
    NOTE_OWN
    + "No interaction of any earlier episode has been judged to complete a required step yet. Shown are the "
    "opening of one episode and its gripper interactions in which the gripper held something while the hand rose, each "
    "with every action chunk from the moment a gripper last reopened to its result; everything else, including how "
    "that episode ended, is left out and appears as <TRAJECTORY_GAP>. They are unfinished attempts: they show how "
    "something was picked up; what followed did NOT complete the step, and SHOWN_INTERACTIONS says what the review "
    "saw. NOT_MET lists the requirements that the review of that episode's final scene did not judge met."
)

NOTE_NEXT = (
    "NEXT PART OF THE REFERENCE (part {n} of {of}): from another of your own episodes, in a different layout. Its "
    "opening, then the interaction(s) listed for this part in SHOWN_INTERACTIONS."
)

END_COMPLETE = "the scene at the end of that episode; the review judged every requirement about the objects met in this scene"

STROKES_INTERACTION = (
    " Some interactions here are not a closing of a gripper: kind strokes is a run of down-and-up strokes of one hand at one "
    "place while its gripper stayed as it was (pressing, pushing, tapping). strokes is how many times the hand went down and "
    "came back up there, as the robot measured it. Such an interaction has three scenes: before the hand went down, the hand "
    "at its lowest point in the first stroke, and after it came back up from the last. Judge it like the others: done when "
    "the scenes show the hand acting on what a required step names; where the step asks for a number of presses or strokes, "
    "it is done only when strokes equals that number. A run on the wrong thing, or with another count, is not_done."
)

STROKES_EPISODE = (
    " An interaction that lists strokes is a run of that many down-and-up strokes of one hand at one place with its gripper "
    "unchanged (pressing, pushing, tapping), counted by the robot; its two scenes are the hand at its lowest point in the last "
    "stroke and after it came back up. A requirement on how often something is pressed or struck is judged from the stroke "
    "counts of the runs whose lowest-point scene shows the hand on it, in their order: met when they match what is required, "
    "not_met when the counts or the order differ, unclear when no scene shows which thing a run acted on."
)

ALIGN_STEPS = (
    "You keep the list of required steps of one robot manipulation task across a stream of episodes, each in a different "
    "layout. Use English. You get the steps listed so far, each with an id, and the required steps that a reviewer listed "
    "for a new episode. For each new step answer same_as: the id of the step listed so far that is the same step, or new when "
    "none is. The same step means the same kind of object has to end up in the same place or state; its colour, model, "
    "position or wording may differ between layouts. A requirement on the scene (for example a container left upright) or on "
    "the robot itself is matched the same way. Two new steps never take the same id."
)

NOTE_INTERRUPTED = (
    " The first action chunk of source episode {n} was interrupted by the controller, and the policy issued a new "
    "chunk from where the robot stood. The first chunk shown for that episode is the {rows} action rows that were "
    "executed at its first {rows} steps: the executed rows of the interrupted chunk, then the first rows of the next."
)
