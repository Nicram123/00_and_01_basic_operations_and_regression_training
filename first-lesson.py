import tensorflow as tf
import numpy as np
import tensorflow_probability as tfp
import matplotlib as plt 

'''
first section 
'''

# 4 / 4 = 100 dni = 3 miesiące 

#print(tf.__version__)
# create tensors with tf.constant()
scalar = tf.constant(7)
print(scalar)
# check the number of dimenssion of tensor 
print(scalar.ndim) # n dim 
# create a vector 
vector = tf.constant([10, 10])
vector 
# check the dim of our vector 
print(vector.ndim)
# matrix has more than 1 dim 
matrix = tf.constant([[10, 7], 
                      [7, 10]])
matrix
print(matrix.ndim)
# create another matrix 
another_matrix = tf.constant([[10., 7.],
                             [3., 2.], 
                             [8., 9.]], dtype=tf.float16) # specify data type with dtype parameter 
another_matrix.ndim
# Let's create a tensor (3 dimension )

tensor_3d = tf.constant([[[10., 7.], 
                          [3., 2.]], 

                         [[8., 9.], 
                          [1., 5.]], 

                         [[4., 6.], 
                          [7., 8.]]])
tensor_3d
tensor_3d.ndim

# create tensors with tf.Variable 
changeable_tensor = tf.Variable([10, 7])  # tf.Variable([10, 7])
unchangeable_tensor = tf.constant([10, 7])
changeable_tensor, unchangeable_tensor
# Let't try change one of the elements in our cha... 
changeable_tensor[0].assign(7) # [1].assign(90)
changeable_tensor

# unchangeable_tensor[0].assign(0) -> assignment mistake 
# unchangeable_tensor

# creating random tansors 

random_1 = tf.random.Generator.from_seed(42)   # tf.random.Generator.from_seed(42)
random_1 = random_1.normal(shape=(3, 2))


random_2 = tf.random.Generator.from_seed(42)
random_2 = random_2.normal(shape=(3, 2)) # tensor z liczbami (pseudo)losowymi z rozkładu normalnego 

# random_1 == random_2 (True )


# shuffle the order of elements in a tensor 
# (nie uczymy naszej sieci zaleznosci jaka jest kolejnosc ktore nie sa zwiazane z rzeczywistymi cechami naszego obrazu dlatego aby uniknac tego mieszamy zdjecia )  

# shuffle a tensor (Valuable for when you want to shuffle your data so the inherent order does not effect learning )

not_shuffled = tf.constant([ [10., 7.],
                             [3., 2.], 
                             [8., 9.] ]) 
not_shuffled.ndim


tf.random.set_seed(42) # global level random seed 
# shuffled our non-shuffled tensor 
tf.random.shuffle(not_shuffled, seed=40) # operation level random seed 

# exercise 5 random tensors and shufffle them
 
# Jeśli nie ustawisz globalnego seed (czyli np. tf.random.set_seed(42)), globalny generator będzie generował losowe liczby za każdym razem w nowy sposób, co wpływa również na operację shuffle, nawet jeśli lokalny seed jest ustawiony.


# creating tensors from Numpy arrays 
# others ways to make tensors  
tf.ones([10, 10]) # all of ones , 10 of 10 
tf.ones(shape=(10, 10))
# create tensors of all zeros 

tf.zeros(shape=(3, 4)) # of all zeros 

# You can also turn Numpy arrays into tensors 
# tensors can be run on GPU much faster than arrays in Numpy 


numpy_A = np.arange(1, 25, dtype=np.int32) # from 1 to 24
numpy_A
A = tf.constant(numpy_A, shape=(2, 3, 4)) # 2 * 3 * 4 = 24 
# X = tf.constant(some_matrix)
# y = tf.constant(vector) 

# Getting information about tensors

# shape 
# rank 
# Axis or dim 
# Size 

# Create a rank 4 tensor (4 dimensions)
rank_4_tensor = tf.zeros(shape=[2, 3, 4, 5])
rank_4_tensor
rank_4_tensor.shape, rank_4_tensor.ndim, tf.size(rank_4_tensor)
# shape=[2, 3, 4, 5]  , rank=4      , size=120 = 2 * 3 * 4 * 5( ilosc elementów )

# Get various attributes of our tensor 
print("Datatype of every el:", rank_4_tensor.dtype)
print("Number of dim (rank)", rank_4_tensor.ndim)
print("Shape of Tensor :" , rank_4_tensor.shape)
print("Elements along the 0 axis:", rank_4_tensor.shape[0])
print("Elements along the last axis:", rank_4_tensor.shape[-1])
print("The total number of elements in our tensor: ", tf.size(rank_4_tensor).numpy())


# Indexing and expanding tensors 

# indexing as python list 
rank_4_tensor = tf.zeros(shape=[2, 3, 4, 5])
rank_4_tensor[:2, :2, :2, :2] # get the first 2 el of each dim 

# get the first el from each dim from each index except for the final one 
rank_4_tensor[:1, :1, :1, :]

rank_2_tensor = tf.constant([[10, 7], 
                             [3, 4]])
rank_2_tensor
rank_2_tensor.shape, rank_2_tensor.ndim

# Get the last item of each of row of our 2 rank tensor  
rank_2_tensor[:, -1]

# reshape (add extra dim )
# Add in extra dim to our rank 2 tensor 

rank_3_tensor = rank_2_tensor[..., tf.newaxis] # every axis before last one include newaxis
rank_3_tensor

# Alternative to tf.newaxis 
tf.expand_dims(rank_2_tensor, axis=-1) # -1 means expand the final axis 

# try to other way 
tf.expand_dims(rank_2_tensor, axis=0) # expand the 0-axis 


### Manipulating tensors ( tensors operations )

# Basic operations 
# You can add values to tensor using the addition operator
tensor = tf.constant([[10, 7], 
                      [3, 4]])
#tensor + 10 # do not rewrite a tensor ( temporary operation )

# Original tensor  is unchached 
#tensor = tensor + 10 # rewrite my tensor 
#tensor 

# Multiplication also works 

#tensor * 10

# Substraction 

tensor - 10 

# We can use the tensorflow built-in function too 
tf.multiply(tensor, 10) # tf.multiply , tf.matmul

tensor # still unchached 

### Matrix multiplication 
# In machine learning, matrix multiplication is one of the most common tensor operations 

print(tensor)
tf.matmul(tensor, tensor) # multiply our matrix 

# Matrix multiplication with Python operator "@"

# tensor * tensor each with each 

tensor @ tensor # same tf.matmul(tensor, tensor)

tensor.shape

# Create a tensor (3, 2)

X = tf.constant([[1,2], 
                       [3, 4], 
                       [5, 6]])

#  Create another (3, 2 ) tensor 

Y = tf.constant([[7,8], 
                       [9, 10], 
                       [11, 12]])

X, Y

# Try to multiply tensors of same shape 

# Let's change the shape of Y 
tf.reshape(Y, shape=(2, 3))

# Try to multiply X by reshaped Y
X @  tf.reshape(Y, shape=(2, 3))

# same 
tf.matmul(X, tf.reshape(Y, shape=(2, 3))) # (3, 2), (2, 3) -> (2, 2)

# Try change the shape X instead Y 
tf.matmul(tf.reshape(X, shape=(2, 3)) , Y) # (2, 3), (3, 2) -> (2, 2)

# Can do the same with transponse 
X, tf.transpose(X), tf.reshape(X, shape=(2, 3))

# Try matrix multiplication with transponse rather than reshape 
tf.matmul(tf.transpose(X), Y) 

### The dot product 
X, Y 
tf.tensordot(tf.transpose(X), Y, axes=1) # first axes 

# Generally when performing matrix multiplication on two tensors and one of the axes does not line up, you will transponse rather than reshape one of the tensors to get satisfy matrix multiplication rules 

### Changing the data type on a tensor 

# create a new tensor with default datatype  (float32)

B = tf.constant([1.7, 7.4])
B.dtype

C = tf.constant([7, 10])
C.dtype

# Change from float32 to float16 (reduce precission )

# Change from float32 to float16 (reduce precission )

D = tf.cast(B, dtype=tf.float16)
D, D.dtype

# Change from int32 to float32
E = tf.cast(C, dtype=tf.float32)
E

E_float16 = tf.cast(E, dtype=tf.float16)
E_float16

### Aggregating tensors

# Agregating tensors = condensing them from multiple values down to a smaller amount of values

D = tf.constant([-7, -10])
D

tf.abs(D)

# Create a random tensor with values between 0 and 100 of size 50

E = tf.constant(np.random.randint(0, 100, size=50)) 
E

tf.size(E), E.shape, E.ndim

# Find a min

tf.reduce_min(E)

# find a max
tf.reduce_max(E)

# Find a mean 
tf.reduce_mean(E)

# Find a sum
tf.reduce_sum(E)

# find the variance and standard deviation of our 'E' tensor using tensor flow methods
tfp.stats.variance(E)

# Find a std 
tf.math.reduce_std(tf.cast(E, dtype=tf.float32))

### Find a positional max and min 

tf.math.reduce_variance(tf.cast(E, dtype=tf.float32))

# Create a new tensor 
tf.random.set_seed(42)
F = tf.random.uniform(shape=[50])
F

# find the positional maximum 
tf.argmax(F)

# Index on our largest value position 
F[tf.argmax(F)]

# Find the max value of F 
tf.reduce_max(F)

# Check for equality 
F[tf.argmax(F)] == tf.reduce_max(F)

# Find the positional minimum 
tf.argmin(F)

# Find the min 
F[tf.argmin(F)]

### Squeezing a tensor (removing all single dim)

# Create a tensor 
tf.random.set_seed(42)
G = tf.constant(tf.random.uniform(shape=[50]), shape=(1,1,1,1,50))
G

G.shape

G_squezed = tf.squeeze(G)
G_squezed, G_squezed.shape

# One-hot encoding tensors 
# Create a list of indices 
some_list = [0, 1, 2, 3] # could be red, green, blue, purple 
# one hot encode our list of indices
tf.one_hot(some_list, depth=4)

# Specify custom values for one hot encoding 
tf.one_hot(some_list, depth=4, on_value="yo i love deep learning", off_value="i also like dance")


### Math function 
# Squaring , log , square root
H = tf.range(1, 10)
H
tf.square(H)

# Find the square-root 
tf.sqrt(tf.cast(H, dtype=tf.float32))

# Find a log 
tf.math.log(tf.cast(H, dtype=tf.float32))


### Tensors and NumPy 

# Tensorflow interacts beutiful with numpy array
J = tf.constant(np.array([3., 7., 10.]))
J

# Convert our tensor to array
np.array(J), type(np.array(J))
# Convert tensor J to a Numpy array 
J.numpy(), type(J.numpy())
J = tf.constant([3.])
J.numpy()[0]

# The default typess of each are slightly different 

numpy_J = tf.constant(np.array([3., 7., 10.]))
tensor_J = tf.constant([3., 7., 10.])
numpy_J.dtype, tensor_J.dtype

### Finding acess to GPUs 
tf.config.list_physical_devices()

