import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt
from music21 import converter, instrument, note, chord, stream

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam

midi_files = glob.glob(r"C:\Users\91723\Downloads\PythonProject\midi_dataset\midi_dataset\*.mid")

print(f"Found {len(midi_files)} MIDI files.")
print(f"Found {len(midi_files)} MIDI files: {midi_files}")

notes = []

for file in midi_files:
    try:
        midi = converter.parse(file)
        print(f"Parsing {file}")

        parts = instrument.partitionByInstrument(midi)
        if parts:
            notes_to_parse = parts.parts[0].recurse()
        else:
            notes_to_parse = midi.flat.notes

        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))
    except Exception as e:
        print(f"Error parsing {file}: {e}")

print(f"Total notes extracted: {len(notes)}")

with open("data/notes.pkl", "wb") as f:
    pickle.dump(notes, f)

pitchnames = sorted(set(notes))
note_to_int = {note: number for number, note in enumerate(pitchnames)}

sequence_length = 100
network_input = []
network_output = []

for i in range(0, len(notes) - sequence_length):
    seq_in = notes[i:i + sequence_length]
    seq_out = notes[i + sequence_length]
    network_input.append([note_to_int[note] for note in seq_in])
    network_output.append(note_to_int[seq_out])

n_patterns = len(network_input)
print(f"Total sequences: {n_patterns}")

network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
network_input = network_input / float(len(pitchnames))
network_output = to_categorical(network_output)

model = Sequential()
model.add(LSTM(512, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
model.add(Dropout(0.3))
model.add(LSTM(512, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(256))
model.add(Activation('relu'))
model.add(Dropout(0.3))
model.add(Dense(len(pitchnames), activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001))

model.summary()

checkpoint = ModelCheckpoint(
    "weights.best.keras",  
    monitor='loss',
    verbose=1,
    save_best_only=True,
    mode='min'
)

history = model.fit(network_input, network_output, epochs=5, batch_size=64, callbacks=[checkpoint])

def generate_notes(model, network_input, pitchnames, note_to_int, int_to_note, num_generate=500):
    start = np.random.randint(0, len(network_input)-1)
    pattern = network_input[start]
    prediction_output = []

    for note_index in range(num_generate):
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(len(pitchnames))

        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)

        pattern = np.append(pattern, index)
        pattern = pattern[1:len(pattern)]

    return prediction_output

# def create_midi(prediction_output, filename="output.mid"):
def create_midi(prediction_output, filename="output.mid"):
    offset = 0
    output_notes = []

    for pattern in prediction_output:
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes_objs = []
            for current_note in notes_in_chord:
                n = note.Note(int(current_note))
                n.storedInstrument = instrument.Piano()
                notes_objs.append(n)
            new_chord = chord.Chord(notes_objs)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            n = note.Note(pattern)
            n.offset = offset
            n.storedInstrument = instrument.Piano()
            output_notes.append(n)

        offset += 0.5

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=filename)
    print(f"MIDI file saved as {filename}")

model.load_weights("weights.best.keras")

int_to_note = {number: note for number, note in enumerate(pitchnames)}

prediction_output = generate_notes(model, network_input, pitchnames, note_to_int, int_to_note, num_generate=500)
# create_midi(prediction_output, filename="generated_music.mid")
create_midi(prediction_output, filename="generated_music.mid")

plt.plot(history.history['loss'])
plt.title("Model Loss During Training")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.show()