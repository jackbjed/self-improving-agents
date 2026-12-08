The real robot. Versions of the program have been run on the real robot, by an operator who watched each episode and
gave its verdict. Those episodes are yours to study:

list_real_episodes [NAME ...]  without names: how to read an episode, and one line per episode (the version that
                              ran, the operator's verdict and note). With names (at most 4): each one in full:
                              its moves until contact as the program saw them, its looks, and the names of its
                              images
read_real_output --episode NAME [--start-line N] [--max-lines N] [--contains TEXT] [--no-trace]
                              a real episode's output: what the program printed and, on lines starting with "#", every
                              robot command with its result and the arm's MEASURED tool position after it (the real
                              robot has no truth)
view_real_images --episode NAME --names NAME ...
                              images of a real episode (written into pictures/, at most 6 a call): look_NN_<camera> (the colour image that camera gave the
                              program at its NN-th look), look_NN_<camera>_depth (that look's depth as a picture:
                              near red, far blue, the scale on top; black = NO depth), look_NN_<camera>_nodepth (the
                              colour image with the pixels that had no depth in magenta), shown_... (what the
                              program handed over with robot.show), asked_NN_k (the k-th image of the program's
                              NN-th robot.ask), and video_scene_<t>s / video_wrist_<t>s (frames of the two cameras'
                              videos, t the rig's time)
read_real_depth --episode NAME --look LOOK [--u0 N] [--v0 N] [--u1 N] [--v1 N]
                              the depth a real camera gave at a look, as numbers: the values (mm along the camera's
                              axis, as a Frame's depth; 0 = no depth) on a grid over a window of pixels, and the
                              window's statistics; with the camera's intrinsics

You cannot run anything on the real robot in this session: the practice is in the simulator, as before. The simulator
is the one this skill was developed in: where the real robot behaves differently, the simulator does not show it.

Your result is the version you submitted last. The operator will run it on the real robot again, on scenes like
those of the real episodes (the same kinds of objects, set out anew), and it is judged there first. It is also run
on the simulated final evaluation described above, where it should do no worse than v<<submitted>> did.

When you are done, your final submit (--final) must carry --summary FILE: a file of yours with your own summary of this session, for the
people who run the robot. Say what you learned from the real episodes (name them), what you changed in the skill
and why, what you tested and how it came out, what you expect on the real robot, and what stays uncertain. Plain
text, a page or so.
