import tensorflow as tf
import numpy as np
import tensorflow_probability as tfp
import matplotlib.pyplot as plt 
from tensorflow.keras.utils import plot_model
import pandas as pd

### NEURAL NETWOK REGRESSION
# regression analisys = relation between independent variable (income, predictors) and dependdent variable (outcome )

# optimizer = improve the pattern between input and output variables
# loss function = how wrong relation is between input and output variable 

# Introduction to Regression with Networks in TensorFlow
# predicting a numerical variable based on some other combination of variables , evev shorter ... predicting a number.

### Creating so data to view and fit  

# Create a features 
X = np.array([-7.0, -4.0, -1.0, 2.0, 5.0, 8.0, 11.0, 14.0]) # independent x, input features 

# Create labels 

y = np.array([3.0, 6.0, 9.0, 12.0 , 15.0 , 18.0, 21.0, 24.0]) # dependent y , labels 

# X = tf.reshape(X, (-1, 1))

# Visualize it 
plt.scatter(X, y);

# y == X + 10

# Input and output shapes 

# Create a demo tensor for a housing price prediction problem 

house_info = tf.constant(["bedroom", "bethroom", "garage"])
house_price = tf.constant([939700])
house_info, house_price
input_shape = X.shape
output_shape = y.shape
input_shape, output_shape

# skalar ma RANK = 0 thats why we have () in X[0].shape rank 0 == lack of shape

# Turn our numpy arrays into tensors 

X = tf.constant(X, dtype = tf.float32)
y =  tf.constant(y, dtype = tf.float32)

X,  y
input_shape = X[0].shape
output_shape = y[0].shape
input_shape, output_shape

## Steps in modelling with TensorFlow 
# 1. Creating a model - define the input and output layers, as well as the hidden layers of a deep learning model 
# 2. Compiling a model - define the loss func which tells us how our model wrong it is ) and the optimizer which tells our model how to improve the patterns its learning 
# and evaluation metrics (what we can use to interpret the performance our model )
# 3. fitting a model - try to find patterns between X & y (features and labels )
# when we found a patterns to a training data we might evaluate a model on our testing data 

# Set random seed 
tf.random.set_seed(42)
# Create a model using the Sequential API (sequentially go through the following )
model = tf.keras.Sequential([
  tf.keras.layers.Dense(1)  # because we take one number and we want to predict one number                                  
])

# or model.add(tf.keras.layers.Dense(1))
# 2. Compiling the model 
model.compile(loss=tf.keras.losses.mae, # mean absolute error MAE = sum(abs(yi - xi))/n , measures of errors between paired observations (y = predicted , x= observe )
optimizer = tf.keras.optimizers.SGD(), # stochastic gradient descent
metrics=["mae"] # tells us that we use tf.keras.losses.mae 
)   # sum(|yi - xi|)/n  y - predicted , x - observe  how wrong our predictions are 
# tf.keras.losses.mae = computes the mean absolute error between labels and predictions, tells us how wrong are our predictions 
# tf.keras.optimizers.SGD , tells our model how to improve the patterns its learning   
# 3. fit a model 
model.fit(tf.expand_dims(X, axis=-1), y, epochs=5) # look at X and y and try to figure out the patterns and you have got 5 opportunities going through all of the X and y values and figure out relatio
# Sequential - grupuje liniowy stos warstw w model , uzywa funkcji wnioskowania 
# Check out X and y 
X, y

# Try and make a prediction using our model 
x_input = tf.constant([[17.0]])
y_pred = model.predict(x_input)
y_pred + 11 

# Improving our model 
# We can improve our model, by altering the steps we took to create a model 
# 1) Creating a model - here we might add more layers, increase the number of hidden units (all calls neurons ), within each of the hidden layers , change the activation function of each layer 

# 2) Compiling a model - here we might change the optimization function or the **learning rate** of the optimazation function 

# 3) Fitting a model - here we might fitting a model for more **epochs** (leave it training a model) or on more data (more examples to learn for)

# Let's rebuild our model 
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1)
])

# 2. Compile the model 
model.compile(loss=tf.keras.losses.mae, 
              optimizer = tf.keras.optimizers.SGD(),
              metrics = ["mae"])

# Fit the model 
model.fit(tf.expand_dims(X,-1), y, epochs=100)


# Remind ourselfes of the data 
X, y

# improved 
x = tf.constant([17.0])
model.predict(x)

# Let's see if we make another changes 
# 1. Create a model (extra hidden layer with 100 hidden units)

model = tf.keras.Sequential([
 tf.keras.layers.Dense(100, activation="relu"),  # activation="relu"
 tf.keras.layers.Dense(1)   
])

# 2. compile a model
model.compile(loss="mae", 
              optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),  # learning_rate = 0.01 
              metrics=["mae"])

# Fit the model 
model.fit(tf.expand_dims(X,-1), y, epochs=100)

# Let's try to make our prediction 

model.predict(tf.constant([17.0]))

# 1) How we can improve the model 
# Adding layers 
# Improve the numbers of hidden units
# change the activation functions
# Change the optimization functions 
# change the learning rate (the most important parameter )
# Fitting the more data 
# Fitting for longer 

# Evaluating a model 

# Build a model -> fit it -> evaluate it -> tweak a model -> evaluate it -> tweak a model -> fit it -> evaluate it -> ... 

# When it comes to evaluation... there are 3 words you should memorize: VIZUALIZE  *3

# It's good idea to vizualize :
# the data (data are we working with , what does it look like ?)
# The model itself - What does our model it like ? 
# The training of a model , how does a model perform while it learns ?
# the predictions of the model - how do the predictions of a model line up against the ground truth (the original labels )

# Make a bigger data set
X = tf.range(-100, 100, 4)
X


# Make a bigger data set
X = tf.range(-100, 100, 4)
X

y = X + 10

# Make labels to the data set

# Visualize a data 
plt.scatter(X, y)

### The 3 sets 
# 1. The training set - the model learns from this data which is (typically 70-80% of the total data you have available )
# 2. Validation set - the model gets tuned on this data (dostrajany na tych danych nasz model ) - 10 - 15 % of the data available.
# 3. Test set - the model gets evaluated on this data to test what it has learned, 10 - 15 % of the total data available  

# Course materials(training set ) -> Practise exam (Validation data) -> Fianal exam (test set )

# Check the length of how many samples we have 
len(X)

# Split the data into train and test sets 
X_train = X[:40] # first 40 are training samples (80 % percent the data )
y_train = y[:40]

X_test =  X[40:] # last 10 testing samples ( 20 % )
y_test  = y[40:]

len(X_train), len(X_test)

### Vizualizing the data , now we have  got our data in training and test sets... 

plt.figure(figsize=(10,7))
# PLot training data in blue 
plt.scatter(X_train, y_train, c='b', label="Training data")
# Plot test data in green 
plt.scatter(X_test, y_test, c='g', label="Testing data ")
# Show a legend 
plt.legend();

# Let's have a look at how to build a neural network for our data 

# Craete a model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(1)
])

# Compile the model 
model.compile(loss=tf.keras.losses.mae, 
              optimizer = tf.keras.optimizers.SGD(), 
              metrics=["mae"])
# fit the model 
# model.fit(X_train, y_train, epochs=100)

# Vizualizing the model 

model.summary()





X = tf.range(-100, 100, 4)
X

# Make a bigger data set
X = tf.range(-100, 100, 4)
X

y = X + 10

X_train = X[:40] # first 40 are training samples (80 % percent the data )
y_train = y[:40]

X_test =  X[40:] # last 10 testing samples ( 20 % )
y_test  = y[40:]

# Let's create a model which builds automatically by defining the input_shape argument in the first layer
tf.random.set_seed(42)
# Create a model ( same as above )
model = tf.keras.Sequential([
    
    tf.keras.layers.Dense(100, input_shape=[1]),         # beacuse we give one number to predict one number
    tf.keras.layers.Dense(1)
]) # learning_rate
# Compile the model
model.compile(loss=tf.keras.losses.mae,
              optimizer = tf.keras.optimizers.SGD(),
              metrics=["mae"])
model.summary()  # Dense means fully connected
# Total params - total number of parameters in the model, 
# Trainable param = these are the param (patterns ) the model can update as it trains. 
# non - trained param = this param are not updated during training ( this is typical when you bring in already learn patterns or param from other models during
# **transfer learning **)


# Resource = For a more in-depth overview of the trainable param within a layer, check out MIT's intro to deep learning video

# **Exercise - try playing around with the number of hidden units , how that effects the number of param (total and trainable ) by calling 'model.summary()' **

# Let's fit our model to the training data


### Evaluating our model predictions with regressionevaluation matrix

model.fit(tf.expand_dims(X_train,-1), y_train, epochs=100, verbose=0)


# Get a summary of our model
model.summary()



plot_model(model=model, show_shapes=True)      #plot_model(model=model, show_shapes=True)
# Vizualizing our model prediction
# To vizualize predictions , it is a goood idea to plot them against the ground truth labels
y_pred = model.predict(X_test)
y_pred
y_test

# Let's create ploting function
def plot_predictions(train_data=X_train,
                     train_labels = y_train,
                     test_data = X_test,
                     test_labels = y_test,
                     predictions = y_pred):
  plt.figure(figsize=(10, 7))
  # Plot training data in blue
  plt.scatter(train_data, train_labels, c='b', label="Training data")
  # Plot testing data in green
  plt.scatter(test_data, test_labels, c='g', label="Testing data")
  # Plot models predictions in red
  plt.scatter(test_data, predictions, c='r', label="Predictions")
  plt.legend();
plot_predictions()


y_pred = model.predict(X_test)
### new 
# ### Evaluating our model predictions with regressionevaluation matrix
# Depending on the problem you are working on, there will be different evaluation matrics to evluate your model performance 
# Since we are working on a regression, two of the main metrics: 
# MAE: mean absolute error, "on average, how wrong it is each my models predictions "  MAE = sum(abs(yi - xi ))/n  , od 1 do n   labels - features , n - all samples/ all the predictions 
# MSE - mean square error , "square the average error " MSE = sum(abs(Yi - Yi_ )**2)/n,  Yi_ it means y predictions , when larger errors are more significant than smaller errors
# Huber (combination of MSE and MAE)

# Evaluate the model on the test set 

model.evaluate(X_test, y_test)

tf.constant(y_pred), y_test

#tf.squeeze(y_pred)

## Calculate the mean absolute error 
mae_metric = tf.keras.metrics.MeanAbsoluteError() # 
# Aktualizacja stanu metryki z prawdziwymi i przewidywanymi wartościami
mae_metric.update_state(y_test, y_pred) # 
# Pobranie wyniku MAE
mae = mae_metric.result().numpy()
mae

## Calculate the MSE 
mse = tf.keras.metrics.MeanSquaredError()
mse.update_state(y_test, y_pred)
mse = mse.result().numpy()
mse

# Make some function to re-use MAE and MSE
def mae(y_true, y_pred):
  mae = tf.keras.metrics.MeanAbsoluteError()
  mae.update_state(y_true, y_pred)
  return mae.result().numpy()


def mse(y_true, y_pred):
  mse = tf.keras.metrics.MeanSquaredError()
  mse.update_state(y_true, y_pred) 
  return mse.result().numpy()

### Running experiments to improve our model

# Get more data - more examples for your model to train on (more opportunities to learn
# patterns between feature and labels )
# Make your model larger () more complex data - this might come in form of more layers
# or more hidden units in each lyers 
# Train for longer - give your model more of chance to find a patterns in the data 

X_train, y_train

def plot_predictions(train_data=X_train,
                     train_labels = y_train,
                     test_data = X_test,
                     test_labels = y_test,
                     predictions = y_pred):
  plt.figure(figsize=(10, 7))
  # Plot training data in blue
  plt.scatter(train_data, train_labels, c='b', label="Training data")
  # Plot testing data in green
  plt.scatter(test_data, test_labels, c='g', label="Testing data")
  # Plot models predictions in red
  plt.scatter(test_data, predictions, c='r', label="Predictions")
  plt.legend();


# Let's do 3 modelling experiments:
# 1) 'model_1' - same as the original but, 1 layer , trained for 100 epochs
# 2) 'model_2' - 2 layer , trained for 100 epochs (the best ) 
# 3) 'model_3' - 2 layer , trained for 500 epochs

## Model 1

tf.random.set_seed(42)
model = tf.keras.Sequential(
    [
        tf.keras.layers.Dense(1)
    ]
)
model.compile(loss='mae',
              optimizer = tf.keras.optimizers.SGD(),
              metrics=["mae"])
model.fit(tf.expand_dims(X_train, -1), y_train, epochs=100)  #    
y_preds_1 = model.predict(X_test)
plot_predictions(predictions=y_preds_1)
# Calculate model_1 evaluation metrics
mae_1 = mae(y_test, y_preds_1)
mse_1 = mse(y_test, y_preds_1)
mae_1, mse_1

# Craete mode_2


## Model 2
tf.random.set_seed(42)
model_2 = tf.keras.Sequential([
    tf.keras.layers.Dense(10),
    tf.keras.layers.Dense(1)
])
model_2.compile(loss='mae',
                optimizer=tf.keras.optimizers.SGD(),
                metrics=["mse"])
model_2.fit(tf.expand_dims(X_train,-1), y_train, epochs=100)
# Make and plot predictions of model_2
y_pred_2 = model_2.predict(X_test)
plot_predictions(predictions=y_pred_2)
# Evaluation matrix 
mae_2 = mae(y_test, y_pred_2)
mse_2 = mse(y_test, y_pred_2)
mae_2, mse_2




# Craete mode_3
tf.random.set_seed(42)
model_3 = tf.keras.Sequential([
    tf.keras.layers.Dense(10),
    tf.keras.layers.Dense(1)
])
model_3.compile(loss='mae',
                optimizer=tf.keras.optimizers.SGD(),
                metrics=["mae"])
model_3.fit(tf.expand_dims(X_train,-1), y_train, epochs=500)
# Make and plot predictions of model_2
y_pred_3 = model_3.predict(X_test)
plot_predictions(predictions=y_pred_3)
# Evaluation matrix 
mae_3 = mae(y_test, y_pred_3)
mse_3 = mse(y_test, y_pred_3)
mae_3, mse_3




# compare 

import pandas as pd
# Let's compare our models results using pd.DataFrame
model_results = [["model_1",mae_1, mse_1],
                 ["model_2",mae_2, mse_2], 
                 ["model_3",mae_3, mse_3]]
all_results = pd.DataFrame(model_results, columns=['model', 'mae', 'mse'])
all_results
## Tracing your experiments 
# Resource : TensorBoard 
# Weights & Biases

### Saving our model 
# Using Save model
model.save("best_model_SavedModel_format.keras")
# HDF5 format


model.save("best_model.h5")
## Loading in a saved model 



# Load in 
loaded_h5_model = tf.keras.models.load_model("best_model.h5") # tf.keras.models.load_model()
loaded_h5_model.summary()
# Compare model_2 predictions with SavedModel format model predictions
model_preds = model.predict(X_test)
loaded_h5_model_preds = loaded_h5_model.predict(X_test)
model_preds == loaded_h5_model_preds
mae(y_true=y_test, y_pred=model_preds) == mae(y_true=y_test, y_pred=loaded_h5_model_preds)
# Load in 


# Download a model ( of any other file ) from Google Colab  
# from google.colab import files 
# files.download("/content/best_model.h5")
# A larger example 


# Import the required libraries 
# Read in the insurance dateset 
insurance = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv")
insurance
# One hot encode - all by numbers by pandas
insurance_one_hot = pd.get_dummies(insurance, dtype=float) # get_dummies
insurance_one_hot.head()

# Create x & y values (features and labels)
X = insurance_one_hot.drop("charges", axis=1) # wszystkie kolumny oprócz charges 
y = insurance_one_hot["charges"] # tylko charges 
# View X 
X.head()
# View y
y.head()
# Create training and test sets 

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
len(X), len(X_train), len(X_test)
# Buils a neural network 
tf.random.set_seed(42)
insurance_model = tf.keras.Sequential([
    tf.keras.layers.Dense(10),
    tf.keras.layers.Dense(1)
])
# Compile the model 
insurance_model.compile(loss=tf.keras.losses.mae,
                        optimizer = tf.keras.optimizers.SGD(),
                        metrics=["mae"])
insurance_model.fit(X_train, y_train, epochs=100)




# Check the results of the insurance model on the test data 
# insurance_model.evaluate(X_test, y_test)
# y_train.median(), y_train.mean()
tf.random.set_seed(42)
insurance_model_2 = tf.keras.Sequential([
    tf.keras.layers.Dense(100),
    tf.keras.layers.Dense(10),
    tf.keras.layers.Dense(1)
])
# Compile the model 
insurance_model_2.compile(loss=tf.keras.losses.mae,
                        optimizer = tf.keras.optimizers.Adam(),
                        metrics=["mae"])
insurance_model_2.fit(X_train, y_train, epochs=100)
# Evaluate
insurance_model_2.evaluate(X_test, y_test)
# Set random set 
tf.random.set_seed(42)
insurance_model_3 = tf.keras.Sequential([
    tf.keras.layers.Dense(100),
    tf.keras.layers.Dense(10),
    tf.keras.layers.Dense(1)
])
# Compile the model 
insurance_model_3.compile(loss=tf.keras.losses.mae,
                          optimizer = tf.keras.optimizers.Adam(),
                          metrics=["mae"])
history = insurance_model_3.fit(X_train, y_train, epochs=200)
insurance_model_3.evaluate(X_test, y_test)
# Plot history (also known as a training curve)
pd.DataFrame(history.history).plot()           # pd.DataFrame(history.history).plot()
plt.ylabel("loss")
plt.xlabel("epochs")


# Early stopping callback
### Preprocessing data (normalization and standardization )
# normalization change the values of numeric columns in dataset to a common scale 
# original distribution is the same 
# standardization - removes the mean and divides each value by the standard diviation 
#X["age"].plot(kind="hist")
#X["bmi"].plot(kind="hist")
# X["children"].value_counts()
# towards Data Science = Scale, Standarize, or Normalize with Scicit - Learn 
# Read in the insurance data frame
 
 
 
insurance = pd.read_csv("https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/refs/heads/master/insurance.csv")
insurance
# To pepare our data We can borrow a few classes from Scicit lelarn 
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.model_selection import train_test_split



# Create a column transformer  
ct = make_column_transformer(
    ( MinMaxScaler(), ["age", "bmi", "children"] ), # Turn all values in this column between 0 and 1
    ( OneHotEncoder(handle_unknown="ignore"), ["sex", "smoker", "region"] )         )
# Create X & y 
X = insurance.drop("charges", axis=1)
y = insurance["charges"]
X_train, X_test, y_train, y_test = train_test_split(X, y ,test_size=0.2, random_state=42) 
# Fit the column transformer to our training data 
ct.fit(X_train)
# Transforming training and test data with normalization (MinMaxScalar) 
# and OneHotEncoder
# zgodnie z nauczonymi transformacjami przeksztalca dane 
X_train_normal = ct.transform(X_train)
X_test_normal = ct.transform(X_test)    # X = independent , features , y = labels, dependent , 
y_train
# What does our data look like now 
X_train.loc[0]
X_train_normal[0]
X_train.shape, X_train_normal.shape
# Build a neural network model 
tf.random.set_seed(42)
insurance_model_4 = tf.keras.Sequential(
    [
        tf.keras.layers.Dense(100), 
        tf.keras.layers.Dense(10), 
        tf.keras.layers.Dense(1), 
    ]
)
insurance_model_4.compile(loss=tf.keras.losses.mae, 
                          optimizer = tf.keras.optimizers.Adam(), 
                          metrics = ["mae"])
insurance_model_4.fit(X_train_normal, y_train, epochs=100)
# Evaluate our model trained on normalized data 
insurance_model_4.evaluate(X_test_normal, y_test) # X_test_normal, y_test



