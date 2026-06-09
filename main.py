import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf
import datetime
import matplotlib.pyplot as plt
import pandas as pd
from pyspark.sql.window import Window
from pyspark.sql import functions as f
from pyspark.sql.types import IntegerType

spark = SparkSession \
    .builder \
    .appName("Our first Python Spark SQL example") \
    .getOrCreate()

path = "./sparkify_log_small.json"
file= spark.read.json(path)

# Data Exploration 
# View 5 records 
print(file.take(5))
#print(file.head(5))

# Print the schema
file.printSchema()

# Describe the dataframe

file.describe().show()


# Describe the statistics for the song length column


# Count the rows in the dataframe
print(
    file.count()
)   

# Select the page column, drop the duplicates, and sort by page
file.select("page").dropDuplicates().sort("page").show()

# Select data for all pages where userId is 1046
#file.select("page").where(file.userId == "1046").show()
file.select(["userId", "firstname", "page", "song"]).where(file.userId == "1046").show()

# # Calculate Statistics by Hour
get_hour = udf(lambda x:datetime.datetime.fromtimestamp(x / 1000.0) \
               . hour, IntegerType()) #to return as integer 
file = file.withColumn("hour", get_hour(file.ts))
file.show(5)

songs = file.filter(file.page == "NextSong") \
    .groupBy(file.hour) \
    .count() \
    .orderBy(file.hour.cast("float"))

songs.show()

songspd=songs.toPandas()
songspd.hour = pd.to_numeric(songspd.hour)

plt.scatter(songspd["hour"],songspd["count"])
plt.xlim(-1, 24)
plt.ylim(0, 1.2 * max(songspd["count"]))
plt.xlabel("Hours")
plt.ylabel("Count")
plt.show()

# Select just the NextSong page
file.where(file.page=='NextSong').show()

# # Drop Rows with Missing Values
print(file.dropna().count())
# How many are there now that we dropped rows with null userId or sessionId?

# how = 'any' or 'all'. If 'any', drop a row if it contains any nulls. If 'all', drop a row only if all its values are null.
# subset = list of columns to consider
filed = file.dropna(how="any", subset=["userId","sessionId"])
print(filed.count())

# select all unique user ids into a dataframe
file.select("userId").distinct().show()

# Select only data for where the userId column isn't an empty string (different from null)
print(file.filter(file.userId != "").count())

# # Users Downgrade Their Accounts
# 
# Find when users downgrade their accounts and then show those log entries. 
file.filter(file.page =="Submit Downgrade").show()


# Create a user defined function to return a 1 if the record contains a downgrade
dg = udf(lambda X:1 if X == "Submit Downgrade" else 0, IntegerType()) 

# Select data including the user defined function
file = file.withColumn("Downgraded",dg("page"))
file.show(5)

# Partition by user id
# Then use a window function and cumulative sum to distinguish each user's data as either pre or post downgrade events.

wi = Window.partitionBy("userId").orderBy("ts")
file = file.withColumn("phase", f.sum("Downgraded").over(wi))
file.show()

# Fsum is a cumulative sum over a window - in this case a window showing all events for a user
# Add a column called phase, 0 if the user hasn't downgraded yet, 1 if they have



# Show the phases for user 1138 
file.where(file.userId == "1138") \
    .sort("ts") \
    .show()