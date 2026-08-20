import os

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import (
    AgentDetails,
    PromptAgentDefinition,
    RaiConfig,
)
from azure.identity import DefaultAzureCredential
from azure.mgmt.cognitiveservices import CognitiveServicesManagementClient
from azure.mgmt.cognitiveservices.models import RaiPolicy
from openai import BadRequestError
from dotenv import load_dotenv

load_dotenv()


def create_guardrail(
    guardrail_name: str,
    foundry_resource_name: str,
    resource_group_name: str,
    subscription_id: str,
):
    # DOCS: https://learn.microsoft.com/en-us/rest/api/aiservices/accountmanagement/rai-policies/create-or-update

    # Create a cognitive services client
    cognitive_services_client = CognitiveServicesManagementClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
    )

    # Define your Responsible AI Policy (Guardrail) configuration:
    rai_policy = {
        "properties": {
            "basePolicyName": "Microsoft.Defaultv2",
            "contentFilters": [
                {
                    "name": "jailbreak",
                    "blocking": True,
                    "source": "Prompt",
                    "enabled": True,
                },
                {
                    "name": "indirect_attack",
                    "blocking": True,
                    "source": "Prompt",
                    "enabled": True,
                },
                {
                    "blocking": False,
                    "enabled": False,
                    "name": "Hate",
                    "severityThreshold": "High",
                    "source": "Prompt",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Hate",
                    "severityThreshold": "Medium",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Sexual",
                    "severityThreshold": "High",
                    "source": "Prompt",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Sexual",
                    "severityThreshold": "Medium",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Selfharm",
                    "severityThreshold": "High",
                    "source": "Prompt",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Selfharm",
                    "severityThreshold": "Medium",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Violence",
                    "severityThreshold": "Medium",
                    "source": "Prompt",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Violence",
                    "severityThreshold": "Medium",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Jailbreak",
                    "source": "Prompt",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Protected Material Text",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Protected Material Code",
                    "source": "Completion",
                },
                {
                    "blocking": True,
                    "enabled": True,
                    "name": "Profanity",
                    "source": "Prompt",
                },
            ],
            "mode": "Asynchronous_filter",
        }
    }
    rai_policy: RaiPolicy = cognitive_services_client.rai_policies.create_or_update(
        resource_group_name=resource_group_name,
        account_name=foundry_resource_name,
        rai_policy_name=guardrail_name,
        rai_policy=rai_policy,
    )

    # The guardrail should now appear in the Foundry UI
    return rai_policy


def get_project_client() -> AIProjectClient:
    """Get an instance of the AIProjectClient."""
    endpoint = os.getenv("FOUNDRY_PROJECT_ENDPOINT")
    return AIProjectClient(endpoint=endpoint, credential=DefaultAzureCredential())


def create_agent(
    foundry_project_client: AIProjectClient,
    agent_name: str,
    model_deployment: str,
    instructions: str,
    guardrail_id: str,
) -> AgentDetails:
    agent_details: AgentDetails = foundry_project_client.agents.create_version(
        agent_name=agent_name,
        definition=PromptAgentDefinition(
            model=model_deployment,
            instructions=instructions,
            rai_config=RaiConfig(rai_policy_name=guardrail_id),
        ),
    )
    return agent_details


if __name__ == "__main__":
    # Create a guardrail
    rai_policy = create_guardrail(
        guardrail_name="loan-officer-agent-guardrail",
        foundry_resource_name=os.getenv("FOUNDRY_RESOURCE_NAME"),
        resource_group_name=os.getenv("RESOURCE_GROUP_NAME"),
        subscription_id=os.getenv("SUBSCRIPTION_ID"),
    )

    # Create an agent with the Guardrail created above
    agent_name = "loan-officer-agent"

    instructions = """\
You are the Loan Officer Agent. 
You are responsible for evaluating loan applications and providing recommendations based on the applicant's financial 
information. Do not provide any advice or recommendations that could be considered discriminatory, offensive, or harmful.
"""

    project_client = get_project_client()

    agent_details = create_agent(
        project_client,
        agent_name=agent_name,
        model_deployment="gpt-5.6-luna",  # must be deployed in the Foundry project
        instructions=instructions,
        guardrail_id=rai_policy.id,
    )

    # Chat with the agent, view verbose output.
    openai_client = project_client.get_openai_client(agent_name=agent_name)

    conversation = openai_client.conversations.create()
    print(f"Created conversation with id: {conversation.id}")

    while True:
        user_input = input(
            "Enter a prompt for the loan officer agent. Use 'quit' to exit.\nUSER: "
        ).strip()
        if user_input.lower() == "quit":
            print("Exiting chat.")
            break

        try:
            response = openai_client.responses.create(
                conversation=conversation.id,
                input=user_input,
            )
            print(f"AGENT: {response.output_text}\n")

        except BadRequestError as e:
            print(f"ERROR:\n{e.response.json()}")
