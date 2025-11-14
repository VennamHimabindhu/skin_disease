import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint

train_dir = "combined_dataset/train"
test_dir = "combined_dataset/test"

img_size = (224, 224)
batch_size = 32

train_gen = ImageDataGenerator(rescale=1/255, rotation_range=25, zoom_range=0.2, horizontal_flip=True)
test_gen = ImageDataGenerator(rescale=1/255)

train_data = train_gen.flow_from_directory(train_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical")
test_data = test_gen.flow_from_directory(test_dir, target_size=img_size, batch_size=batch_size, class_mode="categorical")

base_model = MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
base_model.trainable = False  # freeze for transfer learning

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
output = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

checkpoint = ModelCheckpoint("skin_model_10class_transfer.h5", monitor="val_accuracy", save_best_only=True, mode="max")

history = model.fit(train_data, validation_data=test_data, epochs=10, callbacks=[checkpoint])

model.save("skin_model_10class_transfer_final.h5")
print("✅ Transfer Learning Model Trained Successfully!")
