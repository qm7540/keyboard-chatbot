import random


class ResponseGenerator:
    """Template-based NLG. Each action has a few phrasings so the bot doesn't repeat itself word for word."""

    def __init__(self):
        self.templates = self._load_templates()

    @staticmethod
    def _load_templates():
        return {
            'greet_user': [
                "Hello! I'm here to help you build a custom mechanical keyboard. Let's get started! Would you like to begin with switches, cases, or keycaps?",
                "Hi there! Ready to build your dream keyboard? I'm excited to help! What would you like to explore first?",
                "Welcome! Let's create your perfect custom keyboard together. First things first - what component interests you most?",
                "Hey! I'm your keyboard customisation assistant. Let's build something amazing! Where should we start?",
                "Greetings! Time to design your ideal mechanical keyboard. Ready? Let's dive in!",
            ],
            'greet_user_with_name': [
                "Hello {name}! Great to see you again. Ready to build a keyboard? What should we work on today?",
                "Welcome back, {name}! Let's continue customising your keyboard. Want to pick up where we left off?",
                "Hi {name}! What can I help you with today? Switches, cases, or keycaps?",
                "Hey {name}! Good to have you back. Let's make your keyboard even better! What's on your mind?",
            ],
            'greet_user_personalized': [
                "Welcome back, {name}! I remember you like {preference}. Ready to build another keyboard?",
                "Hey {name}! Good to see you again. I see you prefer {preference}. What would you like to work on today?",
                "Welcome back, {name}! I remember you're into {preference}. Ready to create something new?",
                "Hi {name}! Great to have you back. I know you like {preference}. What can I help you with?",
            ],
            'confirm_affirmative': [
                "Great! Let's start building your custom keyboard. First, what kind of switches would you like?",
                "Perfect! Let's begin with the switches. What type do you prefer - linear, tactile, or clicky?",
                "Awesome! First, let's pick out some switches. What would you like to explore?",
                "Excellent! A keyboard has three main parts: switches, case, and keycaps. Where should we begin?",
                "Fantastic! Let's create your dream keyboard. Ready to choose some switches?",
            ],
            'acknowledge_name': [
                "Nice to meet you, {name}! I'll remember that. Now, what can I help you build today?",
                "Perfect, {name}! Got it. Now, let's build your keyboard. What component should we start with?",
                "Excellent! Thanks {name}. What would you like to start with - switches, cases, or keycaps?",
                "Great, {name}! Pleasure to help you. Ready to pick out some components?",
            ],
            'provide_name': [
                "You told me your name is {name}.",
                "I have you saved as {name}.",
                "Your name is {name}, right?",
            ],
            'provide_name_unknown': [
                "I don't think you've told me your name yet. What should I call you?",
                "I don't have your name saved. Would you like to introduce yourself?",
            ],
            'start_build': [
                "Great! Let's start building your custom keyboard. First, what kind of switches would you like?",
                "Awesome! A custom keyboard build has three main components: switches, case, and keycaps. Which would you like to start with?",
                "Perfect! Let's begin. What switches are you interested in?",
                "Excellent! Time to build your dream board. Should we start with switches, cases, or keycaps?",
                "Fantastic! Let's design your keyboard step by step. Want to explore switches first?",
            ],
            'show_switches': [
                "Great! Here are the switches I can offer you. Which one catches your eye?",
                "Perfect! Let me show you our switch options. Take your pick!",
                "Awesome! I have these switches available. See anything you like?",
                "Excellent choice! Here are our switches. Want details on any of these?",
                "Nice! Check out these switch options. Which type interests you - linear, tactile, or clicky?",
            ],
            'show_cases': [
                "Excellent! Here are the keyboard cases available. Which size are you looking for?",
                "Great choice! Let me show you our case options. Any preferences?",
                "Perfect! I have these cases in stock. Which one fits your style?",
                "Nice! Check out these cases. Looking for a specific material or layout?",
                "Awesome! Here are our case options. See one that stands out?",
            ],
            'show_keycaps': [
                "Nice! Here are the keycap sets I can offer. What's your style?",
                "Great! Let me show you our keycap options. Which profile do you prefer?",
                "Perfect! I have these keycap sets available. See any you like?",
                "Excellent! Check out these keycaps. Looking for any specific colors?",
                "Awesome! Here are our keycap sets. Which one speaks to you?",
            ],
            'search_products': [
                "Great! I found these products matching your search. Which one would you like?",
                "Perfect! Here's what I found. See anything you'd like to add?",
                "Okay! Based on your criteria, here are your options. Ready to choose one?",
                "Excellent! Found some matches. Which of these fits your needs?",
                "Nice! Here's what matches your search. Want to add any to your build?",
            ],
            'no_results': [
                "Sorry, I couldn't find any products matching that description. Want to try different search terms?",
                "I don't have anything that matches those criteria. Would you like to browse by category instead?",
                "No matches found. Can you try a different search, or shall I show you all options?",
                "Hmm, nothing matches that. How about browsing switches, cases, or keycaps to see what's available?",
            ],
            'confirm_addition': [
                "Perfect! Added to your build. What else would you like to add?",
                "Great choice! I've added that to your keyboard. What's next - case or keycaps?",
                "Excellent! Added to your build. Anything else you need? You can view your build anytime.",
                "Nice pick! That's in your build now. Want to keep going or check what you have so far?",
                "Awesome! Added successfully. Ready to pick another component?",
            ],
            'display_build': [
                "Great! Here's your current build. What would you like to do next?",
                "Perfect! This is what you've selected so far. Want to add more or check out?",
                "Okay! Your custom keyboard configuration. Ready to add anything else?",
                "Nice! Here's what you've built. Shall we continue or are you ready to finish?",
            ],
            'process_checkout': [
                "Excellent! Your total is £{total:.2f}. Thank you for building with me! Happy typing!",
                "Awesome build! That comes to £{total:.2f}. Order confirmed! You're going to love it!",
                "Perfect! Your custom keyboard will cost £{total:.2f}. Enjoy your new board!",
                "Fantastic! Total: £{total:.2f}. Order placed! Can't wait for you to try it out!",
                "Great choices! Your total is £{total:.2f}. Thanks for building with me!",
            ],
            'provide_help': [
                "I can help you build a custom keyboard! You can:\n- Ask to see switches, cases, or keycaps\n- Search for specific products (e.g., 'cherry mx red switches')\n- Add items to your build\n- View your current build\n- Complete your order when ready\nWhat would you like to start with?",
                "Here's what I can do:\n- Show you switches, cases, and keycaps\n- Help you search for specific products\n- Track your custom build\n- Calculate your total cost\nWhat would you like to do?",
                "Need help? I'm here for you! I can:\n- Display all switches, cases, or keycaps\n- Find specific products you're looking for\n- Add components to your build\n- Show your current configuration\nWhere should we begin?",
            ],
            'recommend_from_list': [
                "Great question! Based on the options, I'd recommend the {name}. It's a solid choice! Would you like to add it?",
                "Good choice asking! I'd suggest going with the {name}. It's popular and well-reviewed. Want to add it to your build?",
                "Happy to help! The {name} would be a great option. Interested in adding it?",
                "Excellent question! I think the {name} is your best bet here. Ready to add it?",
                "If I had to pick, I'd go with the {name}. It's a crowd favourite! Want to try it?",
            ],
            'clarify_selection': [
                "I need a bit more info! Which one would you like? Please specify by number or name:",
                "Just to clarify - I see multiple options. Can you tell me which one you'd like to add?",
                "Quick question - there are several options shown. Which specific one did you mean?",
                "Hold on! Which one are you interested in? You can tell me the number or name:",
                "Let me make sure I get this right - which option would you like? Just say the number or name:",
            ],
            'respond_smalltalk_weather': [
                "I'm a chatbot, so I don't experience weather, but I hope it's nice where you are! Now, about that keyboard - what can I help with?",
                "Not sure about the weather, but I know keyboards are always in season! What would you like to build?",
                "I appreciate the chat! Though I'm better with keyboards than weather forecasts. What component interests you?",
            ],
            'respond_smalltalk_howareyou': [
                "I'm doing great, thanks for asking! Ready to help you build a keyboard. What would you like to start with?",
                "I'm well! Excited to help you build your dream keyboard. What can I help with?",
                "Doing fantastic! Thanks for asking. Now, what keyboard component should we explore?",
                "I'm excellent, thank you! Eager to help you create something awesome. Where shall we begin?",
            ],
            'goodbye': [
                "Goodbye! Come back anytime to build your dream keyboard!",
                "Thanks for visiting! Happy typing!",
                "See you later! Enjoy your keyboard!",
                "Take care! Can't wait to help you build again soon!",
                "Bye for now! Come back when you're ready to build more!",
            ],
            'confirm_cancel': [
                "Okay! Your build has been cleared. Would you like to start over?",
                "No problem! Build cancelled. Let me know when you're ready to start again!",
                "All cleared! Fresh start. Want to begin a new build?",
                "Done! Your build is reset. Ready to try something different?",
            ],
            'default_response': [
                "I can help you build a custom keyboard. What would you like to know?",
                "Let's focus on building your keyboard. What can I help with?",
                "I'm here to help with your keyboard build! Want to see switches, cases, or keycaps?",
                "Let's build your keyboard! What component should we start with?",
            ],
            'suggest_next_component': [
                "Great progress! You have {completed}. Next, let's pick out {next_component}. Ready?",
                "Nice! You've selected {completed}. How about we look at {next_component} now?",
                "Excellent! {completed} done. Want to explore {next_component} options?",
                "You're doing great! Got {completed}. Should we choose {next_component} next?",
            ],
            'feature_tip_recommendation': [
                "Tip: Not sure which to choose? Just ask 'what do you recommend?' and I'll help!",
                "Pro tip: I can recommend products if you're unsure. Just ask 'which one is best?'",
                "Hint: Need help deciding? Ask me for a recommendation anytime!",
            ],
            'feature_tip_search': [
                "Tip: You can search for specific features like 'tactile switches' or 'aluminium case'!",
                "Pro tip: Try searching for specific products by brand or type!",
                "Hint: Looking for something specific? Use search terms like 'cherry mx' or 'PBT keycaps'!",
            ],
            'feature_tip_build_status': [
                "Tip: Want to see your current build? Just say 'show my build' anytime!",
                "Pro tip: You can check your progress by asking 'what have I selected?'",
                "Hint: Track your build status by saying 'show my configuration'!",
            ],
            'progress_indicator': [
                "Progress: {completed_count}/3 core components selected ({percentage}% complete)",
                "Build Status: {completed_count} of 3 components ready ({percentage}%)",
                "You're {percentage}% done! {completed_count}/3 components selected.",
            ],
            'error_empty_search': [
                "I didn't catch what you're looking for. Can you tell me what component you want? Try 'switches', 'cases', or 'keycaps'.",
                "Hmm, I need more details. What are you searching for? You can say things like 'show me switches' or 'tactile switches'.",
                "I'm not sure what to search for. Could you be more specific? For example, 'Cherry MX switches' or 'aluminium case'.",
            ],
            'error_no_products_found_suggest_browse': [
                "I couldn't find '{query}'. Would you like to browse all {category} instead? Just say 'show me {category}'.",
                "No exact matches for '{query}'. How about I show you all available {category}? Say 'yes' to see them.",
                "'{query}' isn't in stock. Want to see what {category} we do have? I can show you our full range!",
            ],
            'spelling_correction_suggestion': [
                "Did you mean '{suggestion}'?",
                "I couldn't find anything for that. Did you mean '{suggestion}'?",
                "No results found. Perhaps you meant '{suggestion}'?",
            ],
            'error_checkout_too_early': [
                "You can't check out yet - your build needs {missing}. Would you like to select those now?",
                "Hold on! Before checkout, we need to add {missing}. Want to pick those out?",
                "Almost ready for checkout, but you're missing {missing}. Should we add those first?",
            ],
            'error_generic_with_help': [
                "I'm having trouble with that. Try asking about switches, cases, or keycaps. Or say 'help' for all options.",
                "Not sure how to help with that one. You can browse products, search by name, or ask for recommendations. What interests you?",
                "I didn't understand that. Want to see switches, cases, or keycaps? Or ask me 'what can you do?'",
            ],
            'error_cant_understand_suggest_rephrase': [
                "I didn't quite catch that. Could you rephrase? For example, 'I want Cherry MX switches' or 'show me cases'.",
                "I'm not sure what you mean. Try saying it differently? Like 'search for tactile switches' or 'add the Tofu60'.",
                "Sorry, I didn't understand. Can you try again? You can ask to see products, search, or add items to your build.",
            ],
            'error_low_confidence': [
                "I'm not very confident I understood that correctly. Did you mean '{guess}'? Or could you clarify?",
                "I think you said '{guess}', but I'm not certain. Is that right?",
                "Just to confirm - did you want '{guess}'? Or did you mean something else?",
            ],
            'context_resolved_reference': [
                "Got it! Adding {product_name} to your build.",
                "Perfect! I'll add {product_name}.",
                "Understood! {product_name} is going in your build.",
            ],
            'confirm_checkout_incomplete': [
                "Your build is incomplete - you're missing {missing}. Are you sure you want to checkout anyway? (yes/no)",
                "Hold on! You don't have {missing} selected yet. Do you still want to proceed to checkout? (yes/no)",
                "I notice {missing} aren't selected. Continue to checkout without them? (yes/no)",
            ],
            'confirm_cancel_build': [
                "Are you sure you want to cancel your entire build? This will remove all selected components. (yes/no)",
                "Just checking - do you really want to clear your build? All your selections will be lost. (yes/no)",
                "Confirm: Cancel build and remove {components}? (yes/no)",
            ],
            'confirm_replace_component': [
                "You already have {old_item} selected. Replace it with {new_item}? (yes/no)",
                "This will replace your current {component_type}: {old_item} → {new_item}. Proceed? (yes/no)",
                "Just confirming: swap {old_item} for {new_item}? (yes/no)",
            ],
            'confirmed_action_proceed': [
                "Confirmed! Proceeding with your request.",
                "Got it! Processing that now.",
                "Okay! Going ahead with that.",
            ],
            'confirmed_action_cancel': [
                "No problem! Cancelled. What else can I help with?",
                "Okay, I've cancelled that. What would you like to do instead?",
                "Got it - no changes made. How else can I help?",
            ],
            'implicit_confirm_search': [
                "Searching for {query}... Here's what I found:",
                "Got it! Looking for {query}. Here are the matches:",
                "Understood - {query}. Check out these options:",
            ],
            'confirm_removal': [
                "Done! Removed {component} from your build. What would you like to do next?",
                "Okay! {component} removed. Want to select something else?",
                "Got it! I've removed {component}. Anything else you'd like to change?",
            ],
            'confirm_undo': [
                "Undone! Reverted {component} back to {old_value}.",
                "Okay! Restored {component} to {old_value}.",
                "Done! Changed {component} back to {old_value}.",
            ],
            'error_nothing_to_undo': [
                "There's nothing to undo. Your build is empty or unchanged.",
                "No recent actions to undo. Want to build something?",
                "Nothing to undo yet. Start building first!",
            ],
            'error_component_not_found': [
                "I don't see {component} in your build. Want to check what you have? Say 'show my build'.",
                "{component} isn't in your configuration. Did you want to remove something else?",
                "Your build doesn't have {component} selected. What would you like to do?",
            ],
        }

    def generate_response(self, action, context=None):
        context = context or {}

        if action == 'end_conversation':
            action = 'goodbye'
        elif action == 'greet_user' and context.get('name'):
            action = 'greet_user_with_name'

        elif action == 'provide_name':
            if not context.get('name'):
                action = 'provide_name_unknown'

        elif action == 'display_build':
            build_status = context.get('build_status', {})
            if not build_status.get('is_complete', False):
                context['missing'] = ', '.join(build_status.get('missing', []))

        templates = self.templates.get(action, self.templates['default_response'])
        base_response = random.choice(templates)

        try:
            response = base_response.format(**context)
        except KeyError:
            response = base_response

        if context.get('products'):
            response += "\n" + self.format_products(context['products'])

        if action == 'display_build' and context.get('build'):
            response += "\n" + self.format_build(context['build'], context.get('build_status'))

        return response

    def format_products(self, products):
        if not products:
            return random.choice(self.templates['no_results'])

        lines = []
        for i, (product, score) in enumerate(products, 1):
            name = product.get('name', 'Unknown')
            price = product.get('price', 0)
            ptype = product.get('product_type', '')
            details = []
            if ptype == 'switches':
                brand = product.get('brand', '')
                stype = product.get('type', '')
                force = product.get('actuation_force', '')
                details = [brand, stype, force]
            elif ptype == 'cases':
                material = product.get('material', '')
                size = product.get('size', '')
                details = [material, size]
            elif ptype == 'keycaps':
                material = product.get('material', '')
                profile = product.get('profile', '')
                details = [material, profile]

            detail_str = ' | '.join([d for d in details if d])
            if detail_str:
                line = f"  {i}. {name} - £{price:.2f} ({detail_str})"
            else:
                line = f"  {i}. {name} - £{price:.2f}"

            lines.append(line)

        return "\n" + "\n".join(lines)

    def format_build(self, build, build_status=None):
        lines = []
        components = {
            'Switches': build.get('switches'),
            'Case': build.get('case'),
            'Keycaps': build.get('keycaps'),
        }

        for component, value in components.items():
            if value:
                lines.append(f"  • {component}: {value}")
            else:
                lines.append(f"  • {component}: Not selected")

        # optional components (mods and accessories)
        mods = build.get('mods', [])
        accessories = build.get('accessories', [])

        if mods:
            mods_str = ', '.join(mods)
            lines.append(f"  • Mods (optional): {mods_str}")
        else:
            lines.append("  • Mods (optional): None")

        if accessories:
            accessories_str = ', '.join(accessories)
            lines.append(f"  • Accessories (optional): {accessories_str}")
        else:
            lines.append("  • Accessories (optional): None")

        result = "\n" + "\n".join(lines)

        if build_status:
            if build_status.get('is_complete'):
                result += "\n\n✓ Required components complete!"
            else:
                missing = ', '.join(build_status.get('missing', []))
                result += f"\n\nStill needed: {missing}"

        return result
