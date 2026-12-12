"""Write original, fictional examples; not a real sentiment benchmark."""
from pathlib import Path
import pandas as pd
TRAIN = {
'positive': '''I love the new design of this phone
The service was excellent and very friendly
What a wonderful dinner with my family
This purchase was worth every penny
The headphones sound amazing
I am delighted with the delivery
Great work by the support team
The cake tasted delicious
The app works perfectly now
Such a beautiful place to visit
I enjoyed the entire movie
Fantastic quality and fast shipping
The staff made me feel welcome
I would happily recommend this product
The battery life exceeded my expectations
I really appreciate your helpful advice
The concert was brilliant
Our holiday was absolutely lovely
This update is a huge improvement
The meal was fresh and satisfying
I am impressed by the smooth performance
The shoes are comfortable and stylish
A pleasant experience from start to finish
The package arrived safely ahead of schedule
The teacher explained everything clearly
The room was spotless and cozy
Thank you for resolving my issue so quickly
The new feature is incredibly useful
I feel excited about the upcoming release
The coffee here is superb
The price is reasonable for this quality
I am happy with my decision
The camera captures stunning photos
The workshop was informative and engaging
I have no complaints about the service
This is my favorite restaurant in town
The friendly response made my day
The software runs faster than before
A terrific experience overall
The team did an outstanding job''',
'negative': '''I hate the latest phone update
The service was terrible and rude
Our dinner was cold and tasteless
This purchase was a waste of money
The headphones stopped working immediately
I am disappointed with the delivery
The support team ignored my complaint
The cake was dry and stale
The app keeps crashing every day
The place was filthy and overcrowded
The movie was painfully boring
Poor quality and extremely slow shipping
The staff were unhelpful and dismissive
I would never recommend this product
The battery drains far too quickly
Your advice was useless to me
The concert was a complete disaster
Our holiday was ruined by bad service
This update made everything worse
The meal was greasy and unpleasant
I am frustrated by the constant freezing
The shoes hurt my feet
An awful experience from start to finish
The package arrived damaged and late
The instructions were confusing
The room smelled terrible
My issue is still not resolved
The new feature is annoying
I regret buying this subscription
The coffee tasted burnt
The price is outrageous for such poor quality
I am unhappy with my decision
The camera takes blurry photos
The workshop was disorganized
I have many complaints about the service
This is the worst restaurant in town
The response was insulting
The software is slower than before
A dreadful experience overall
The team failed to deliver''',
'neutral': '''The new phone has a six inch screen
The restaurant opens at noon
We ordered two meals and a drink
The purchase receipt is in my email
The headphones use a USB cable
The delivery is scheduled for Thursday
The support team has three members
The cake contains flour and sugar
The app is available on Android
The building is next to the library
The movie lasts ninety minutes
Shipping costs five dollars
The staff wear blue uniforms
The product comes in two sizes
The battery has a capacity of 4000 mAh
The advice column appears on Mondays
The concert begins at eight
Our holiday starts next week
The update was released yesterday
The menu lists vegetarian meals
The performance report is attached
The shoes are available in black
The booking is under my name
The package weighs two kilograms
The instructions are on page six
The room is on the second floor
My issue has ticket number 102
The new feature is in the settings menu
The subscription renews in June
The coffee is served in a cup
The listed price is twenty dollars
My decision will be recorded tomorrow
The camera has two lenses
The workshop runs for three hours
The service desk is near the entrance
The restaurant has twelve tables
The response was sent at noon
The software version is 2.1
The experience survey has five questions
The team meets every Friday'''}
TEST = {
'positive': '''Absolutely thrilled with how easy this was
I loved every bite of the pasta
The quick refund was a pleasant surprise
Excellent value and a beautiful finish
I am grateful for the friendly assistance
The hotel stay was genuinely enjoyable
Wonderful performance from everyone involved
The product feels sturdy and works great
I happily renewed my membership
This made me smile all morning
The installation was surprisingly smooth
I would buy it again without hesitation''',
'negative': '''I am furious that the parcel never arrived
The soup was disgusting and cold
A broken screen after just one day is unacceptable
I feel cheated by the hidden charges
Customer service was no help at all
The hotel bathroom was dirty
The performance was disappointing
The product feels cheap and unreliable
I canceled because the experience was awful
This ruined my entire morning
The installation failed repeatedly
I regret spending my money here''',
'neutral': '''The parcel is listed as dispatched
Soup is included in the lunch menu
The screen measures fifteen inches diagonally
The invoice lists two additional charges
Customer service is available by email
The hotel is located near the station
The performance begins at seven thirty
The product is made from plastic
Membership expires at the end of August
The morning meeting is in room four
Installation requires a network connection
The payment was made on Tuesday'''}
if __name__=='__main__':
    rows=[{'text':s,'label':k,'split':split} for split,groups in [('train',TRAIN),('test',TEST)] for k,block in groups.items() for s in block.splitlines()]
    rows.extend([{'text':'','label':'neutral','split':'train'}, {'text':'bad row','label':'unknown','split':'train'},rows[0].copy()])
    Path('data').mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv('data/demo_sentiment.csv',index=False)
