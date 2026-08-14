# crowd flow optimizer 

ok so basically this project simulates the crowd flow in a space but instead of crowd, we used fluid mechanics to simulate the flow of people as a placeholder(more work to be done
this project used fluid dynamics mathematics and a huggingface AI model to figure out if people are getting crushed and then drops temporary walls to save them. The ai model is still a work in progress but we plan to work on it in the future
we used pygame-ce to make the graphical interface and the peripheral interaction mechanics
and also the pixel transformations use matrix operations from numpy
it's kinda a mess but it works.

### how to run
you need python obviously. and a bunch of libraries because we didn't want to write the math using base python and slow the process down. 

run this in ur terminal:
`pip install numpy scipy pygame-ce Pillow transformers torch`

*(note: u definitely need pytorch or tensorflow installed for the transformers `pipeline` to actually run the CLIP model without throwing a massive fit, we usually just use torch)*

then just do:
`python main.py` (or whatever u named the file)

### controls so u dont get confused
- **left click & drag:** draw a wall
- **right click & drag:** delete a wall
- **spacebar:** nuke the whole thing and start over
- **esc:** rage quit

### what's actually happening on screen
- green dots = where people spawn (gates)
- yellow/amber dots = where they want to go (exits)
- orange = the AI panicking and dropping a wall to stop a bottleneck
- the panel on the right shows if the AI is awake or not. it downloads the model the first time u run it so give it a sec.

sry for the messy code, we made this in a massive rush.
