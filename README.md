CLIP: text to audio embedding model


TRAINING LOOP: 

    text_embedding = CLIP(text)

    synth_control_parameters = model_to_train(text_embedding)

    audio = custom_beast_synthesizer(synth_control_parameters)

    audio_embedding = CLIP(audio)

    loss = (text_embedding - audio embedding)^2

    model = gradient_descent(model, loss)

    ... 


TO DO: 
    kinda everything

    1. find or make a synthesizer that has a lot of parametrical controls and is blazing fast at making audio
       1. it has to be a stateful synthesizer, meaning that given a set of parameters as "initial conditions" it will then generate whatever sound with whatever time evolution corresponds to that set of initial parameters -- not a generative sound model that given some parameters will generate a sound patch (sample) like most systems do (DDSP et similar)

    2. understand the best tradeoff in the model_to_train between accuracy, parameter bottleneck (it has to output so many parameters that control the synthesizer but it's probably going to have less internal parameters itself)

    3. validate that CLIP actually can be used to compute the distance between a piece of text and a sound (you never know)
    4. make/generate a huge list of textual descriptions to embed with CLIP to compute the distance

    5. what if instead of using a fixed neural network that just outputs some fixed values we use something like a neural ODE that directly outputs rich dynamics of the sound frequencies? In this case we remove complexity from the synthesizer which now just has to be a 1D spectrum layer and then below it we put a neural ODE that controls the amplitude of each frequency in time. 
       1. How to enrichen the dynamics of a neural ODE? What are the limits? Can we do very fancy cranky stuff? 
       2. If input_size == output_size in a nODE because it is an ODE so next time step is the same vector size as the current time step, then how to represent control knobs in the nODE? 