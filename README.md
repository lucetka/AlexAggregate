! Known issue which I need to fix !

Corresponding author tickbox :

This is wrong - it does not count genuine corresponding-author country counts.

The current query combines:

authorships.institutions.country_code:XX
authorships.is_corresponding:true/false

However, they are combined with AND at the work level, not at the author level!

Consider a query 
authorships.institutions.country_code:DE
authorships.is_corresponding:true

And consider a  paper with:

Author	  Country	  Corresponding
Author A	Germany	  No
Author B	USA	      Yes

Both filters are satisfied by the paper, even though its corresponding author is American.

The documentation establishes the work-level AND semantics, but does not explicitly demonstrate this exact cross-authorship case. 

Maybe I need to do it like in AlexSmart

